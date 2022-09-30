from bmon import BayesMultiOrderNetwork
from transition_counts import Transitions, TransitionsEMS as _TransitionsEMS
from collections import Counter as _Counter
from collections import defaultdict as _defaultdict
from copy import deepcopy as _deepcopy
from scipy.special import loggamma as _log_gamma
from scipy.sparse import csr_matrix 
import numpy as _np

from functools import lru_cache as _lru_cache

class BayesianEmissionModel():
	def __init__(self, node_to_group, alpha_0 = 1):
		self.node_to_group = node_to_group 
		self.group_to_node = _defaultdict(list)
		for node, group in node_to_group.items():
			self.group_to_node[group].append(node)
		self._nodes_list = list(node_to_group)
		self._alpha_0 = alpha_0
		self._evidence = _Counter({node:0 for node in self._nodes_list})

	def observe_path(self, path, number_of_instances = 1):
		c = _Counter(path)
		if number_of_instances != 1:
			for k in c:
				c[k]*=number_of_instances
		self._evidence += c

	def observe_paths(self, paths):
		for length in paths.lengths():
			for path in paths.paths_of_length(length):
				self.observe_path(path, number_of_instances = paths.path_counter(path))

	def observe_emissions(self,node_counter):
		self._evidence += node_counter

	def loglh_emissions(self, node_counter):
		loglh = 0 
		for group in self.group_to_node:
			selected_node_counter =_Counter({node:node_counter[node] for node in self.group_to_node[group]})
			loglh += self.loglh_node_counts_given_group(group, selected_node_counter)
		return loglh

	def loglh_node_counts_given_group(self,group_id, node_counter):
		"""
			group_id: tuple
			node_counter: dictionary of observed 
			emissions that we want to compute the likelihood for.
			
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
		remaining_nodes = _deepcopy(self.group_to_node[group_id])

		for node in node_counter:
			assert node in remaining_nodes, f"Node {node} in input `node_counter` is not an element of cluster {group_id}"

		sum_a = 0
		sum_loggamma_ai = 0
		sum_x = 0
		sum_loggamma_ai_xi = 0
		
		for node in node_counter:
			a_i = self._get_alpha(group_id, node)
			
			sum_a += a_i
			sum_loggamma_ai += _log_gamma(a_i)

			x_i = node_counter[node]
			sum_x += x_i
			sum_loggamma_ai_xi += _log_gamma(a_i + x_i)
			remaining_nodes.remove(node)

		for node in remaining_nodes:
			a_i = self._get_alpha(group_id, node)
			sum_a += a_i

		return float(sum_loggamma_ai_xi - _log_gamma(sum_a+sum_x) - sum_loggamma_ai + _log_gamma(sum_a))

	def _get_alpha(self, group_id, node): # group_d in input as it wou;d be necessary to use different 1/n priors
		n_path = self._evidence[node]
		alpha = self._alpha_0 + n_path
		assert alpha >= 0, "Alpha should be non-negative"
		return alpha

	def emit_node_from_group(self,group):
		"""
		returns a random node from group.
		"""
		nodes = self.group_to_node[group]
		alphas = [self._get_alpha(group, node) for node in nodes]
		ps = _np.random.dirichlet(alphas)
		return _np.random.choice(nodes, p=ps)



class HOG(object):
	"""
	Higher Order Groups (HOGs)
	"""
	def __init__(self, group_K, group_constraint, node_to_group, group_alpha_0 =1, emissions_alpha_0 = 1):
		self.HOGDynamics = BayesMultiOrderNetwork(group_K,group_constraint, group_alpha_0)  #: p(c_{l}| c_{l-k},..., c_{l-1}) # ===> BMON
		self.node_emissions = BayesianEmissionModel(node_to_group, emissions_alpha_0) #: p(n_{l}|c_{l})			#===> another dirichet for every cluster

	def loglh_path(self,path, number_of_instances = 1): 
		node_counters = _Counter(path)
		if number_of_instances != 1:
			for k in node_counters:
				node_counters[k]*=number_of_instances
		transitions = Transitions(self.HOGDynamics.K)
		transitions.add_path(path, number_of_instances = number_of_instances)
		transitions = transitions.relabel_nodes(self.node_emissions.node_to_group)
		return self.loglh_transitions(transitions,node_counters)

	def loglh_paths(self,paths): 
		node_counters = _Counter()
		for length in paths.lengths():
			for path in paths.paths_of_length(length):
				c = _Counter(path)
				n_of_i = paths.path_counter(path)
				if n_of_i != 1:
					for k in c:
						c[k]*=n_of_i
				node_counters +=  c

		transitions = Transitions(self.HOGDynamics.K)
		transitions.add_paths(paths)
		transitions = transitions.relabel_nodes(self.node_emissions.node_to_group)

		return self.loglh_transitions(transitions, node_counters)

	def loglh_transitions(self, group_transitions, node_counters): #for model-selection
		return self.HOGDynamics._loglh_transitions(group_transitions) + self.node_emissions.loglh_emissions(node_counters)


class MON(object):
	"""Multi-order network model"""
	def __init__(self, max_order, nodes):
		self.max_order = max_order
		self.nodes = nodes
		self.n_nodes = len(self.nodes)
		self.Tmats = {
			i:csr_matrix(shape=(self.n_nodes**i, self.n_nodes )) 
			for i in range(self.max_order+1)
		}
		self.hon_node_to_id = {
			i:{} for i in range(self.max_order+1)
		}

	def import_Tmat(self, order, Tmat:csr_matrix, hon_node_to_id, node_to_id):
		"""
			imports a rectangular transition matrix (csr).
			it keeps the hon_node_to_id (row order), but reodreds the columns, 
			to be in the order of self.nodes
		"""
		assert order<=self.max_order
		assert isinstance(Tmat, csr_matrix)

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
					p = self.Tmats[order][self.hon_node_to_id[hist]]
				)
			)
		return path


class EmissionModel(object):
	"""Frozen Emmision Model"""
	def __init__(self, node_to_group):
		self.node_to_group = node_to_group
		self.nodes = list(node_to_group.keys())
		self.n_nodes = len(self.nodes)
	
	def import_emission_probabilities(self, group, node_to_probabilities:dict):
		assert set(node_to_probabilities.keys()) == {n for n,g in self.node_to_group.items() if g == group}, "mismatch between nodes."
		self.group_to_node_to_probabilities[group] = node_to_probabilities
	
	def emit(self,group):
		nodes = list(self.group_to_node_to_probabilities[group].keys())
		p = [self.group_to_node_to_probabilities[group][n] for n in nodes]
		return _np.random.choice(self.nodes, p =p)

	

# class HOG(object):
# 	"""
# 		Computes likelihood of HOGs (Higher-Order-Groups) from pathway data
# 	"""
# 	def __init__(self, paths, max_order, constraint, alpha_0 = 1, safe_mode = True):

# 		self._constraint = constraint
# 		# defines the max order that we care about
# 		self._max_order = max_order
		
# 		self._alpha_0 = alpha_0
# 		self.safe_mode = safe_mode
# 		if safe_mode:
# 			self._evidence = _TransitionsEMS(max_order,constraint_for_safety=constraint)
# 		else:
# 			self._evidence = _TransitionsEMS(max_order)

# 		self._evidence.add_paths(paths)

		

# 	def opt_order_bayes_factors(self, eps = 150):
# 		"""
# 			opt_order is the largest order that is eps times more likely 
# 			than every order smaller than it. eps = 1 means the 
# 			one that is the most likely is the optimal one.
# 			The default value of eps = 150 denotes that a "very strong" evidence
# 			is required for rejecting the smaller order in favour of a higher one 
# 			(see Kass & Raftery 1995 "Bayes Factors" Journal of the 
# 			American Statistical Association, Vol. 90, No. 430.
# 			(Jun., 1995), pp. 773-795.)
# 		"""
# 		log_lh = {}
# 		for order in range(self._max_order+1):
# 			model = BayesMultiOrderNetwork(order, alpha_0 = self._alpha_0, constraint = self._constraint)
# 			log_lh[order] = model._loglh_transitions(transitionsEMS.export_transitions(order))
		
# 		opt_order = 0
# 		for order in range(1, max_order+1):
# 			opt = True
# 			for alt_order in range(order):
# 				if log_lh[order] < log_lh[alt_order] + log(eps):
# 					opt = False
# 			if opt:
# 				opt_order = order
# 		return opt_order, log_lh

# 	def likelihood(self, node_to_group):
# 		# emission_probabilities = get_emission_probabilities(paths_lk._paths,node_to_role)

# 		emission_probabilities = self._evidence._stationary_transitions[0]  ():{A:n}


# 			# likelihood += p_nj_ck*T_roles[ix_c_hist,ix_c_future]
# 		return log_likelihood, group_dynamics, node_probabilities 




# 	def get_single_BMON(self, K):
# 		assert K <= self._max_order, f"input K cannot be larger than the max_order {self._max_order}"
# 		bmon = BayesMultiOrderNetwork(K, self._constraint, self._alpha_0, safe_mode=self.safe_mode)
# 		for k in range(K):
# 			bmon._evidence._transitions[k] = self._evidence._start_transitions[k]
# 		bmon._evidence._transitions[K] = self._evidence._stationary_transitions[K]
# 		return bmon




# 	def relabel_nodes(self, node_to_label): # still def from BMON
# 		relabeled_evidence = {k:self._evidence[k].relabel_nodes(node_to_label) for k in range(self._max_order)}
# 		relabeled_constraint = relabeled_evidence[min(self._evidence)]._constraint
# 		relabeled_model = BayesMultiOrderNetwork(
# 			nodes = set(node_to_label.values()),
# 			max_order = self._max_order, 
# 			alpha_0= self._alpha_0,
# 			constraint=relabeled_constraint, 
# 		)
# 		for k_transitions in relabeled_evidence.values():
# 			relabeled_model._observe_k_transitions(k_transitions)
# 		return relabeled_model




    # emission_probabilities = get_emission_probabilities(paths_lk._paths,node_to_role)

    # relabeled_BMON = initial_BMON.relabel_nodes(node_to_role)
    # T_roles, ho_role_node_to_index, index_to_ho_role_node = relabeled_BMON.transition_matrix(max_order)

    # likelihood = 0
    # for i,j in zip(*T.nonzero()): # over all ho-node-transitions at max_order
    #     nj = index_to_hon_node[j][-1]
    #     ck = node_to_role[nj]
    #     p_nj_ck = emission_probabilities[ck][nj]
    #     #
    #     c_hist = tuple([node_to_role[n] for n in index_to_hon_node[i]])
    #     c_future = tuple([node_to_role[n] for n in index_to_hon_node[j]])
    #     ix_c_hist = ho_role_node_to_index[c_hist]
    #     ix_c_future = ho_role_node_to_index[c_future]
    #     #
    #     likelihood += p_nj_ck*T_roles[ix_c_hist,ix_c_future]