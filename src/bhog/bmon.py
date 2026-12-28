import numpy as _np
from collections import defaultdict as _defaultdict 
from collections import Counter as _Counter 
from copy import deepcopy as _deepcopy
from scipy.special import loggamma as _log_gamma
from scipy.special import gammainc as _gammainc
import scipy.sparse as _sparse
from sklearn.preprocessing import normalize

from .transition_counts import Transitions as _Transitions
from .transition_counts import TransitionsEMS as _TransitionsEMS
from .constraint import Constraint as _Constraint
from .paths import Paths

from tqdm import tqdm
from functools import lru_cache as _lru_cache
from .paths import canonical_nodes as _canonical_nodes

#################################################################################################
#########################################               #########################################
#########################################     B-MultiOrderNetwork     #########################################
#########################################               #########################################
#################################################################################################

def log(x):
	return _np.log(x)

class MultiOrderNetwork(object):
	"""Multi-order network model"""
	def __init__(self, max_order, nodes):
		self.max_order = max_order
		self.nodes = list(nodes)
		self.node_to_id = {n:i for i,n in enumerate(self.nodes)}
		self.n_nodes = len(self.nodes)
		self.Tmats = {i:None for i in range(self.max_order+1)}
		self.hon_node_to_id = {
			i:{} for i in range(self.max_order+1)
		}

	def import_Tmat(self, order, Tmat:_sparse.csr_matrix, hon_node_to_id, node_to_id):
		"""
			imports a rectangular transition matrix (csr).
			it keeps the hon_node_to_id (row order), but reodreds the columns, 
			to be in the order of self.nodes
		"""
		assert order<=self.max_order
		assert isinstance(Tmat, _sparse.csr_matrix)

		places = _np.array(
    		[node_to_id[self.nodes[i]]
			for i in range(Tmat.shape[1]) ]
			)
		self.Tmats[order] = Tmat[:,places][:]
		self.hon_node_to_id[order] = hon_node_to_id
	
	def generate_path(self,length):
		path = []
		for i in range(length):
			order = min(self.max_order, i)
			hist = tuple(path[-order:])
			path.append( 
				_np.random.choice( 
					self.nodes, 
					p = _np.asarray(self.Tmats[order][self.hon_node_to_id[order][hist]].todense()).flatten()
				)
			)
		return tuple(path)

	def generate_paths(self,n_paths, path_length):
		paths = Paths()
		for _ in tqdm(range(n_paths)):
			paths.add_path(self.generate_path(path_length))
		return paths
	
class BayesMultiOrderNetwork(object):
	"""
		This model describes which event comes after a certain chain of events.
		The chain  of events is called history `history`, while the next event is
		called `future`. Therefore the model estimates probabilities of type:
		
		p(future|history)

		The model observes paths of various length, and models the transitions
		in them. 

	"""
	def __init__(self, max_order, constraint, alpha_0 = 1, safe_mode = True):

		self._constraint = constraint
		# defines the max order that we care about
		self.K = max_order
		
		self._alpha_0 = alpha_0
		self.safe_mode = safe_mode
		if safe_mode:
			self._evidence = _Transitions(max_order,constraint_for_safety=constraint)
		else:
			self._evidence = _Transitions(max_order)

	def observe_paths(self, paths):
		"""
			creates transitions from paths and injests them.
		"""
		if self.safe_mode:
			transitions = _Transitions(max_order = self.K,constraint_for_safety= self._constraint)
		else:
			transitions = _Transitions(max_order = self.K)
		transitions.add_paths(paths)
		self.observe_transitions(transitions)

	def observe_path(self, path, number_of_instances = 1):
		"""
			creates transitions using this one path and injests them.
		"""
		if self.safe_mode:
			transitions = _Transitions(max_order = self.K,constraint_for_safety= self._constraint)
		else:
			transitions = _Transitions(max_order = self.K)
		transitions.add_path(path, number_of_instances = number_of_instances)
		self.observe_transitions(transitions)
	
	def observe_transitions(self, transitions):
		"""
			injests transitions by injesting each k_transition in it.
		"""
		self._evidence = self._evidence + transitions

	def loglh_paths(self, paths):
		"""
			returns the expected loglikelihood of paths
		"""
		if self.safe_mode:
			transitions = _Transitions(max_order = self.K,constraint_for_safety= self._constraint)
		else:
			transitions = _Transitions(max_order = self.K)
		transitions.add_paths(paths)
		return self._loglh_transitions(transitions)

	def likelihood_paths(self, paths):
		return _np.exp(self.loglh_paths(paths))

	def loglh_path(self, path):
		"""
			returns the expected loglikelihood of a path
		"""
		if self.safe_mode:
			transitions = _Transitions(max_order = self.K,constraint_for_safety= self._constraint)
		else:
			transitions = _Transitions(max_order = self.K)
		transitions.add_path(path)
		return self._loglh_transitions(transitions)

	def likelihood_path(self, path):
		return _np.exp(self.loglh_path(path))

	def _loglh_transitions(self, transitions):
		""" returns the expected loglikelihood of transitions"""
		k_transitions = [transitions.transitions_of_order(order) for order in transitions.iter_orders()]
		log_L = map(self._loglh_k_transitions, k_transitions)
		return float(sum(log_L))

	def _std_of_likelihood_transitions(self, transitions):
		""" returns the standard deviation of the likelihood of transitions"""
		double_transitions = _deepcopy(transitions).rescale_counters(2)
		E_sq_p = _np.exp(self._loglh_transitions(double_transitions))
		sq_E_p = _np.exp(self._loglh_transitions(transitions))**2
		return _np.sqrt( E_sq_p - sq_E_p)

	def _std_of_likelihood_single_transition(self, hist, future):
		E_sq_p = _np.exp(self._loglh_per_hist(hist,{future:2}))
		sq_E_p = _np.exp(self._loglh_per_hist(hist,{future:1}))**2
		return _np.sqrt( E_sq_p - sq_E_p)

	def _loglh_k_transitions(self, k_transitions):
		"""
			This function does not do any safety checks, like:
			cheking whether everything from history is among nodes, 
			whether each possible future is in the nodes, etc.
			Do not use on its own, it's risky.
		"""
		# histories = k_transitions.keys()
		# observed_transitions_given_history = [k_transitions[hist] for hist in histories]
		# log_L = map(self._loglh_per_hist, histories, observed_transitions_given_history)
		log_L = map(self._loglh_per_hist, k_transitions.keys(), k_transitions.values())
		return float(sum(log_L))

	def _loglh_per_hist(self, history, observed_transitions_given_history):
		"""
			history: tuple
			observed_transitions_given_history: dictionary of observed 
			transitions that we want to compute the likelihood for.
			

			The likelihood to draw x_j elements j=1..n from a multinomial
			distribution in the independent draws is the simple product:
			
				L = PRODUCT_{j = 1..n} p_j^x_j 

			Since the parameters are drawn from the Dirichlet distribution
			with hyper-parameter vector a, the expected likelihood is:
			
				E[L] = B(a+x) / B(a) 
			
			Where B(a) is multivariate Beta function

						Product{j=1..n} Gamma(a_j)
				B(a) = ----------------------------
						Gamma( Sum_{j=1..n} a_j )
			
			Btw, this is a fraction, xD.

			I compute the log of this function, which means the product 
			becomes a sum.
			
				E[logL]	= 	+ sum(loggamma(a_j+x_j)) 
							- loggamma(sum(a_j+x_j)) 
					  		- sum(loggamma(a_j))
					  		+ loggamma(sum(a_j)) 
		"""
		remaining_futures = self._constraint.future_of(history)

		for future in observed_transitions_given_history:
			if future not in remaining_futures:
				return -float("inf")

		sum_a = 0
		sum_loggamma_ai = 0
		sum_x = 0
		sum_loggamma_ai_xi = 0
		
		for future in observed_transitions_given_history:
			a_i = self._get_alpha(history, future)
			
			sum_a += a_i
			sum_loggamma_ai += _log_gamma(a_i)

			x_i = observed_transitions_given_history[future]
			sum_x += x_i
			sum_loggamma_ai_xi += _log_gamma(a_i + x_i)
			remaining_futures.remove(future)

		for future in remaining_futures:
			a_i = self._get_alpha(history, future)
			sum_a += a_i

		return float(sum_loggamma_ai_xi - _log_gamma(sum_a+sum_x) - sum_loggamma_ai + _log_gamma(sum_a))

	def _get_alpha(self, history, future):
		assert len(history) <= self.K, "History {} too long. It can be at most {} long.".format(history, self.K)
		n_path = self._evidence.get_transition_counter(history, future)
		alpha = self._alpha_0 + n_path
		assert alpha >= 0, "Alpha should be non-negative"
		return alpha

	def next_step_alphas(self, hist):
		"""Dirichlet posterior concentration for the next node given `hist`,
		restricted to graph-admissible successors future_of(hist). Normalising
		these gives the posterior-mean (MAP) next-step distribution."""
		return {future: self._get_alpha(hist, future)
				for future in self._constraint.future_of(hist)}

	def adjacency_matrix_observations(self, order):
		"""
		input:
			order: int
		output:
			matrix:csr_matrix
				of shape=(m,n) where m is the number 
				of hon nodes, and n is the number of nodes

			hon_node_to_row_index:
				dictionary mapping hon_nodes (tuples) to 
				row indexes.
			node_to_col_index:
				dictionary mapping nodes to columns indexes.
		"""

		assert order<=self.K, "Order has to be at most max_order. order = "+str(order)
		assert order>=0, f"Order has to be nonnegative. order = {order}"		

		hon_node_to_index = {}
		index_hon = 0

		node_to_index = {n:i for i,n in enumerate(self._constraint._nodes)}
		
		target = []
		source = []
		value = []
		for hist in self._constraint.iterate_possible_histories(order):
			if hist not in hon_node_to_index:
				hon_node_to_index[hist] = index_hon
				index_hon += 1
			for future in self._constraint.future_of(hist):
				source.append(hon_node_to_index[hist])
				target.append(node_to_index[future])
				value.append(self._evidence.get_transition_counter(hist,future))

		shape = (index_hon, len(self._constraint._nodes))
		A = _sparse.csr_matrix((value, (source, target)), shape=shape)
		return A, hon_node_to_index, node_to_index

	def adjacency_matrix_BaCon(self, order):
		"""
		input:
			order: int
		output:
			matrix:csr_matrix
				of shape=(m,n) where m is the number 
				of hon nodes, and n is the number of nodes

			hon_node_to_row_index:
				dictionary mapping hon_nodes (tuples) to 
				row indexes.
			node_to_col_index:
				dictionary mapping nodes to columns indexes.
		"""

		assert order<=self.K, "Order has to be at most max_order. order = "+str(order)
		assert order>=0, "Order has to be nonnegative. order = "+str(order)		

		hon_node_to_index = {}
		index_hon = 0

		
		node_to_index = {n:i for i,n in enumerate(self._constraint._nodes)}
		

		target = []
		source = []
		value = []
		for hist in self._constraint.iterate_possible_histories(order):
			if hist not in hon_node_to_index:
				hon_node_to_index[hist] = index_hon
				index_hon += 1
			for future in self._constraint.future_of(hist):
				source.append(hon_node_to_index[hist])
				target.append(node_to_index[future])
				value.append(self._get_alpha(hist, future))

		shape = (index_hon, len(self._constraint._nodes))
		A = _sparse.csr_matrix((value, (source, target)), shape=shape)
		return A, hon_node_to_index, node_to_index

	def transition_matrix_sample(self, order):
		"""
			A random sample of a transition matrix from the posterior.
		"""
		
		assert order<=self.K, "Order has to be at most max_order. order = "+str(order)
		assert order>=0, "Order has to be nonnegative. order = "+str(order)		
		A, hon_node_to_index, node_to_index = self.adjacency_matrix_BaCon(order)
		
		rows, cols = A.nonzero()
		new_rows, new_cols, ps = [],[],[]
		for row in _np.unique(rows):
			select = _np.where(rows == row)
			new_rows.append(rows[select])
			new_cols.append(cols[select])
			ps.append(_np.random.dirichlet( A.data[select] ))
		new_rows = _np.concatenate(new_rows)
		new_cols = _np.concatenate(new_cols)
		ps = _np.concatenate(ps)
		T= _sparse.csr_matrix((ps, (new_rows,new_cols)), shape = A.shape)
		return T, hon_node_to_index, node_to_index

	def transition_matrix_BaCon(self, order):
		"""
			A random sample of a transition matrix from the posterior.
		"""
		
		assert order<=self.K, "Order has to be at most max_order. order = "+str(order)
		assert order>=0, "Order has to be nonnegative. order = "+str(order)		
		A, hon_node_to_index, node_to_index = self.adjacency_matrix_BaCon(order)
		return normalize(A, norm="l1", axis=1), hon_node_to_index, node_to_index

	def laplacian_matrix(self,):
		assert False, "Not yet implemented."

	def generate_MON_BaCon(self,):
		mon = MultiOrderNetwork(self.K, nodes=_canonical_nodes(self._constraint._nodes))
		for order in range(self.K+1):
			Tmat, hon_node_to_id, node_to_id= self.transition_matrix_BaCon(order)
			
			mon.import_Tmat(
				order=order,
				Tmat= Tmat,
				hon_node_to_id= hon_node_to_id,
				node_to_id=node_to_id )
		return mon

	def sample_MON(self,):
		mon = MultiOrderNetwork(self.K, nodes=_canonical_nodes(self._constraint._nodes))
		for order in range(self.K+1):
			Tmat, hon_node_to_id, node_to_id= self.transition_matrix_sample(order)
			mon.import_Tmat(
				order=order,
				Tmat= Tmat,
				hon_node_to_id= hon_node_to_id,
				node_to_id=node_to_id )
		return mon

	def generate_random_path_of_length(self, l):
		path = tuple()
		
		@_lru_cache(maxsize = None)
		def futures_and_probabilities(hist):
			futures = tuple(self._constraint.future_of(hist))
			alphas = tuple(self._get_alpha(hist, future) for future in futures)
			probabilities = tuple(_np.random.dirichlet(alphas))
			return (futures, probabilities)

		for i in range(l):
			hist = path[-self.K:]
			futures, probs = futures_and_probabilities(hist)
			# print(futures)
			# print(probs)
			# print(hist)
			next_node = _np.random.choice(futures, p =  probs)
			path = path + (next_node,)
		futures_and_probabilities.cache_clear()
		return path

	def _differential_entropy_of_hist(self,history):
		"""
			history: touple
			
			returns: differential entropy of the parameters p,
					 that we use to model p(future_i|hist)

			Note: this entropy can be negative. And is weird, generally.

			Formula for entropy is:
				H[P] = log B(a) + (a - n) digamma(a) - SUM_{j = 1...n} (a_j - 1)*digamma(aj)

			Where B(a) is multivariate Beta function

						Product{j=1..n} Gamma(a_j)
				B(a) = ----------------------------
						Gamma( Sum_{j=1..n} a_j )
			
			Btw, this is a fraction, xD.

			I compute the log of this function, which means the product 
			becomes a sum.
			
				log B(a) =  sum( loggamma(a_j)) - loggamma(sum(a_j)) 
			
		"""
		futures = self._constraint.future_of(history)
		n = len(futures)

		log_B_a = 0
		sum_a = 0
		sum_ai_digamma_ai = 0
		for future in futures:
			a_i = self._get_alpha(history, future)
			
			sum_a += a_i
			log_B_a += _log_gamma(a_i)
			
			sum_ai_digamma_ai += (a_i - 1)*_digamma(a_i)
		
		log_B_a -= _log_gamma(sum_a)

		H = log_B_a + (sum_a - n)*_digamma(sum_a) - sum_ai_digamma_ai
		return H

def opt_order_bayes_factors(paths, max_order, eps = 150, constraint = None, alpha_0 = 1):
	"""
		opt_order is the largest order that is eps times more likely 
		than every order smaller than it. eps = 1 means the 
		one that is the most likely is the optimal one.
		The default value of eps = 150 denotes that a "very strong" evidence
		is required for rejecting the smaller order in favour of a higher one 
		(see Kass & Raftery 1995 "Bayes Factors" Journal of the 
		American Statistical Association, Vol. 90, No. 430.
		(Jun., 1995), pp. 773-795.)
	"""

	if constraint is None:
		# default advertised by the signature but previously unhandled:
		# BayesMultiOrderNetwork requires a Constraint for future_of().
		from .constraint import NoConstraint as _NoConstraint
		constraint = _NoConstraint(paths._nodes)
	transitionsEMS = _TransitionsEMS(max_order=max_order, constraint_for_safety=constraint)
	transitionsEMS.add_paths(paths)
	log_lh = {}
	for order in range(0,max_order+1):
		model = BayesMultiOrderNetwork(order, alpha_0 = alpha_0, constraint = constraint)
		log_lh[order] = model._loglh_transitions(transitionsEMS.export_transitions(order))
	
	opt_order = 0
	for order in range(1, max_order+1):
		opt = True
		for alt_order in range(order):
			if log_lh[order] < log_lh[alt_order] + log(eps):
				opt = False
		if opt:
			opt_order = order
	return opt_order, log_lh

def probability_of_orders(log_lh):
	"""
		returns the dictionary of probabilities for each order.
	"""
	normalize = max(log_lh.values())
	def loglikelihood_to_prob(loglikelihood):
		if loglikelihood - normalize < -700:
			return 0
		else:
			return _np.exp(loglikelihood - normalize)
	p_of_k = {k:loglikelihood_to_prob(log_lh[k]) for k in log_lh}
	suma = sum(p_of_k.values())
	for k in p_of_k:
		p_of_k[k] /= suma
	return p_of_k


