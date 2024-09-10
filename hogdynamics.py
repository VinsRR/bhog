from bmon import BayesMultiOrderNetwork, MultiOrderNetwork
from transition_counts import Transitions, TransitionsEMS as _TransitionsEMS
from paths import Paths
from constraint import NoConstraint
from collections import Counter as _Counter
from collections import defaultdict as _defaultdict
from copy import deepcopy as _deepcopy
from scipy.special import loggamma as _log_gamma
from scipy.sparse import csr_matrix 
import numpy as _np



from tqdm import tqdm
from  itertools import product, permutations

from functools import lru_cache as _lru_cache




class EmissionModel(object):
	"""Frozen Emmision Model"""
	def __init__(self, node_to_group):
		self.node_to_group = node_to_group
		self.nodes = list(node_to_group.keys())
		self.groups = list(self.node_to_group.values())

		self.n_nodes = len(self.nodes)
		self.group_to_node_to_probabilities = {}
	
	def import_emission_probabilities(self, group, node_to_probabilities:dict):
		assert group in self.groups, "group?"
		assert set(node_to_probabilities.keys()) == {n for n,g in self.node_to_group.items() if g == group}, "mismatch between nodes."
		
		self.group_to_node_to_probabilities[group] = node_to_probabilities
	
	def emit(self,group):
		nodes = list(self.group_to_node_to_probabilities[group].keys())
		p = [self.group_to_node_to_probabilities[group][n] for n in nodes]
		return _np.random.choice(nodes, p =p)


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

	def _get_alpha(self, group_id, node): 
		# group_id in input as it would be necessary to use 1/n priors
		n_path = self._evidence[node]
		alpha = self._alpha_0 + n_path
		assert alpha >= 0, "Alpha should be non-negative"
		return alpha
	
	def node_alphas(self,group):
		nodes = self.group_to_node[group]
		return {node:self._get_alpha(group, node) for node in nodes}


	def emit_node_from_group(self,group):
		"""
		returns a random node from group.
		"""
		nodes = self.group_to_node[group]
		alphas = [self._get_alpha(group, node) for node in nodes]
		ps = _np.random.dirichlet(alphas)
		return _np.random.choice(nodes, p=ps)
	
	def generate_emission_model_sample(self):
		em = EmissionModel(self.node_to_group)
		for g in self.group_to_node:
			ps = _np.random.dirichlet([self._get_alpha(g,n) for n in self.group_to_node[g]])
			p = {n:prob for n,prob in zip(self.group_to_node[g],ps)}
			em.import_emission_probabilities(group=g, node_to_probabilities=p)
		return em

	def generate_emission_model_expectation(self):
		em = EmissionModel(self.node_to_group)
		for g in self.group_to_node:
			ps = _np.array([self._get_alpha(g,n) for n in self.group_to_node[g]])
			ps = ps/ps.sum()
			p = {n:prob for n,prob in zip(self.group_to_node[g],ps)}
			em.import_emission_probabilities(group=g, node_to_probabilities=p)
		return em


class HOG():
	"""
		Higher Order Groups (HOGs)
	"""
	def __init__(self, emission_model, multi_order_network):
		assert isinstance(emission_model, EmissionModel), "emission_model should be an instance of EmissionModel"
		assert isinstance(multi_order_network, MultiOrderNetwork), "emission_model should be an instance of MultiOrderNetwork"
		self.emission_model= emission_model
		self.multi_order_network = multi_order_network

	def generate_paths(self,n_paths, path_length):
		paths = Paths()
		for _ in tqdm(range(n_paths)):
			path = tuple([
				self.emission_model.emit(group) for group in
				 self.multi_order_network.generate_path(path_length)])
			paths.add_path(path)
		return paths


class BHOG(object):
	"""
		Bayesian Higher Order Groups (BHOGs)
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

	def generate_hog_BaCon(self):
		return HOG(
			self.node_emissions.generate_emission_model_expectation(),
			self.HOGDynamics.generate_MON_BaCon())

	def sample_hog(self):
		return HOG(
			self.node_emissions.generate_emission_model_sample(),
			self.HOGDynamics.sample_MON())



def exhaustive_hog_detection(
	paths,
	constraint,
	max_order,
	max_n_groups,
	eps = 150,
	group_alpha_0 =1,
	emissions_alpha_0 = 1
	):
	"""
		opt_order is the largest order that is eps times more likely 
		than every order smaller than it. eps = 1 means the 
		one that is the most likely is the optimal one.
		The default value of eps = 150 denotes that a "very strong" evidence
		is required for rejecting the smaller order in favour of a higher one 
		(see Kass & Raftery 1995 "Bayes Factors" Journal _npnpof the 
		American Statistical Association, Vol. 90, No. 430.
		(Jun., 1995), pp. 773-795.)
	"""

	nodes = list(paths._nodes)
	n_nodes = len(nodes)
	if constraint is None:
		constraint = NoConstraint(nodes)

	transitionsEMS = _TransitionsEMS(max_order=max_order, constraint_for_safety=constraint)
	transitionsEMS.add_paths(paths)

	node_counters = _Counter({node:transitionsEMS._stationary_transitions[0][tuple()][node] for node in nodes})

	p = product(range(max_n_groups),repeat = n_nodes)
	cluster_assignment = p.__next__()
	enumeration_bar = _np.sum(_np.minimum(_np.linspace(0, n_nodes-1, n_nodes),max_n_groups-1) * max_n_groups ** _np.linspace(n_nodes-1, 0, n_nodes))
	i = 0
	loglh_best = -_np.inf
	opt_order = 0
	opt_grouping = tuple([max_n_groups-1]*n_nodes)
	with tqdm(total=enumeration_bar) as pbar:
		while i<enumeration_bar: 
			assert i == _np.sum(cluster_assignment * max_n_groups ** _np.linspace(n_nodes-1, 0, n_nodes))
			if len(set(cluster_assignment)) > _np.max(cluster_assignment):
				node_to_label = dict(zip(nodes,cluster_assignment))
				transitionsEMSclusterassignment = transitionsEMS.relabel_nodes(node_to_label)
				constraintClusterAssignment = constraint.relabel_nodes(node_to_label)
				
				for k in range(max_order+1):
					bhog = BHOG(
						k,
						group_constraint=constraintClusterAssignment,
						node_to_group=node_to_label,
						group_alpha_0= group_alpha_0,
						emissions_alpha_0=emissions_alpha_0
						)
					loglh = bhog.loglh_transitions(
						transitionsEMSclusterassignment.get_transitions_max_order(k),
						node_counters=node_counters
						)
					if loglh > loglh_best:
						loglh_best = loglh
						opt_order = k
						opt_grouping = cluster_assignment

			cluster_assignment = p.__next__()
			i+=1
			pbar.update(1)

	return opt_order,opt_grouping, loglh



def MH_hog_detection_single_node( # end_node
	paths,
	constraint,
	max_order,
	max_n_groups,
	start_node_to_group = None,
	n_iter =10_000, 
	eps = 150,
	group_alpha_0 =1,
	emissions_alpha_0 = 1,
	end_node = None
	):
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

	nodes = list(paths._nodes)
	n_nodes = len(nodes)
	if constraint is None:
		constraint = NoConstraint(nodes)

	transitionsEMS = _TransitionsEMS(max_order=max_order, constraint_for_safety=constraint)
	transitionsEMS.add_paths(paths)

	node_counters = _Counter({node:transitionsEMS._stationary_transitions[0][tuple()][node] for node in nodes})

	
	def opt_order_likelihood(node_to_group):
		
		transitionsEMSclusterassignment = transitionsEMS.relabel_nodes(node_to_group)
		constraintClusterAssignment = constraint.relabel_nodes(node_to_group)
		# loglh_best = -_np.inf
		log_lh = dict()
		for k in range(max_order+1):
			bhog = BHOG(
				k,
				group_constraint=constraintClusterAssignment,
				node_to_group=node_to_group,
				group_alpha_0= group_alpha_0,
				emissions_alpha_0=emissions_alpha_0
				)
			log_lh[k] = bhog.loglh_transitions(
				transitionsEMSclusterassignment.get_transitions_max_order(k),
				node_counters=node_counters
				)

		opt_order = 0
		for order in range(1, max_order+1):
			opt = True
			for alt_order in range(order):
				if log_lh[order] < log_lh[alt_order] + _np.log(eps):
					opt = False
			if opt:
				opt_order = order
			# if loglh > loglh_best + eps:
			# 	loglh_best = loglh
			# 	opt_order = k
		return opt_order, log_lh[opt_order]

	if start_node_to_group is None:
		node_to_group_current = {
			node: _np.random.randint(max_n_groups)
			for node in nodes
		}
	else:
		node_to_group_current = start_node_to_group

	if end_node is not None:
		node_to_group_current[end_node] = -1

	opt_k_current, loglh_current = opt_order_likelihood(node_to_group_current)
	loglh_best = loglh_current
	opt_k_best = opt_k_current
	node_to_group_best = _deepcopy(node_to_group_current)
	loglh_list = [loglh_current]
	for _ in tqdm(range(n_iter)):
		# make a possible new step:
		node_to_group_next = _deepcopy(node_to_group_current)
		change_node = _np.random.choice(list(set(nodes) - {end_node})) 
		change_to_group = _np.random.randint(max_n_groups)
		while change_to_group == node_to_group_next[change_node]:
			change_to_group = _np.random.randint(max_n_groups) 	
		node_to_group_next[change_node] = change_to_group 
		# evalauate the new grouping
		opt_k_next, loglh_next = opt_order_likelihood(node_to_group_next)
		# accept if better, if not, accept with probability of ration of likelihoods
		if _np.random.sample()<_np.exp(loglh_next - loglh_current):
			node_to_group_current = _deepcopy(node_to_group_next)
			opt_k_current = opt_k_next
			loglh_current = loglh_next
			# if better than best, save.
			if loglh_next - loglh_best >=0:
				node_to_group_best = _deepcopy(node_to_group_next)
				opt_k_best = opt_k_next
				loglh_best = loglh_next
		loglh_list.append(loglh_current)
	return opt_k_best,node_to_group_best, loglh_list


def ways2merge(n_groups):
	assert isinstance(n_groups, int), "n_groups have to be integer"
	assert n_groups > 0, "n_groups have to be positive"
	n_possible_merges = n_groups * (n_groups-1) / 2
	return n_possible_merges

def ways2split(n_nodes_per_group):
	n_possible_splits = _np.sum( (2 ** (n_nodes_per_group - 1) ) - 1)
	return n_possible_splits

def refresh_group_names(n2g):
	groups = set(n2g.values())
	map_groups = {g:e for e,g in enumerate(groups)}
	return {n:map_groups[n2g[n]] for n in n2g}

def candidateGroupingMergeOrSplit(n2g):
	assert len(n2g) > 1, "There has to be more than one node to do anything"
	
	n_nodes_per_group_counter = _Counter(n2g.values())
	groups = _np.array(list(n2g.values()))
	n_nodes_per_group = _np.array([n_nodes_per_group_counter[g] for g in groups])
	n2merge = ways2merge(n_groups=len(groups))
	n2split = ways2split(n_nodes_per_group)
	if _np.random.sample()<n2merge/(n2merge+n2split):
		# we merge
		g1,g2 = _np.random.choice(groups, replace=False,size=2)
		candidate_n2g = { n:(g if g!=g2 else g1) for n,g in n2g.items()}
	else:
		# we split
		n_splits_per_group = 2**(n_nodes_per_group-1) - 1
		g_split = _np.random.choice(groups, p=n_splits_per_group/n_splits_per_group.sum())
		g_new = groups.max()+1
		toss = _np.random.randint(0,2,size = n_nodes_per_group_counter[g_split])
		while len(set(toss)) == 1:
			toss = _np.random.randint(0,2,size = n_nodes_per_group_counter[g_split])
		toss = list(toss)
		candidate_n2g = { n:(g if (g!=g_split) or (toss.pop() == 0) else g_new) for n,g in n2g.items()}

	return candidate_n2g

def MH_hog_detection_merge_split(
	paths,
	constraint,
	max_order,
	start_node_to_group = None,
	start_n_groups = 10,
	n_iter =10_000, 
	eps = 150,
	group_alpha_0 =1,
	emissions_alpha_0 = 1
	):
	"""
		opt_order is the largest order that is eps times more likely 
		than every order smaller than it. eps = 1 means the 
		one that is the most likely is the optimal one.
		The default value of eps = 150 denotes that a "very strong" evidence
		is required for rejecting the smaller order in favour of a higher one 
		(see Kass & Raftery 1995 "Bayes Factors" Journal _npnpof the 
		American Statistical Association, Vol. 90, No. 430.
		(Jun., 1995), pp. 773-795.)
	"""

	nodes = list(paths._nodes)
	n_nodes = len(nodes)

	
	if constraint is None:
		constraint = NoConstraint(nodes)
	print("Counting paths...")
	transitionsEMS = _TransitionsEMS(max_order=max_order, constraint_for_safety=constraint)
	transitionsEMS.add_paths(paths)
	print("Paths counted.")

	node_counters = _Counter({node:transitionsEMS._stationary_transitions[0][tuple()][node] for node in nodes})

	
	def opt_order_likelihood(node_to_group):
		
		transitionsEMSclusterassignment = transitionsEMS.relabel_nodes(node_to_group)
		constraintClusterAssignment = constraint.relabel_nodes(node_to_group)
		loglh_best = -_np.inf
		for k in range(max_order+1):
			bhog = BHOG(
				k,
				group_constraint=constraintClusterAssignment,
				node_to_group=node_to_group,
				group_alpha_0= group_alpha_0,
				emissions_alpha_0=emissions_alpha_0
				)
			loglh = bhog.loglh_transitions(
				transitionsEMSclusterassignment.get_transitions_max_order(k),
				node_counters=node_counters
				)
			
			if loglh > loglh_best:
				loglh_best = loglh
				opt_order = k
		return opt_order, loglh_best

	if start_node_to_group is None:
		node_to_group_current = dict(
			zip(
				nodes,
				_np.random.randint(
					0,
					start_n_groups,
					size=n_nodes
				)
			)
		)
	else:
		node_to_group_current = start_node_to_group
	opt_k_current, loglh_current = opt_order_likelihood(node_to_group_current)

	loglh_best = loglh_current
	opt_k_best = opt_k_current
	node_to_group_best = _deepcopy(node_to_group_current)
	loglh_list = [loglh_current]
	for _ in tqdm(range(n_iter)):
		# make a possible new step:
		node_to_group_next = candidateGroupingMergeOrSplit(node_to_group_current)
		# evalauate the new grouping
		opt_k_next, loglh_next = opt_order_likelihood(node_to_group_next)
		# accept if better, if not, accept with probability of ration of likelihoods
		n_ways2merge_current = ways2merge(len(set(node_to_group_current.values())))
		n_ways2split_current = ways2split(_np.array(list(_Counter(node_to_group_current.values()).values())))
		n_ways2merge_next = ways2merge(len(set(node_to_group_next.values())))
		n_ways2split_next = ways2split(_np.array(list(_Counter(node_to_group_next.values()).values())))
		
		if (_np.random.sample() 
			<
			_np.exp(loglh_next - loglh_current) *
			(n_ways2merge_current + n_ways2split_current)
			/
			(n_ways2merge_next + n_ways2split_next)
			):
			node_to_group_current = _deepcopy(node_to_group_next)
			opt_k_current = opt_k_next
			loglh_current = loglh_next
			# if better than best, save.
			if loglh_next - loglh_best >=0:
				node_to_group_best = _deepcopy(node_to_group_next)
				opt_k_best = opt_k_next
				loglh_best = loglh_next
		loglh_list.append(loglh_current)
	return opt_k_best,refresh_group_names(node_to_group_best), loglh_list

def ways2recombine_per_pair(n1,n2):
	"""
		n1 number of nodes in group g1
		n2 number of nodes in group g2
	"""
	return float(2**(n1 + n2 - 1) - 1)

def ways2recombine(n2g):
	n_nodes_per_group = _np.array(list(_Counter(n2g.values()).values()))
	n_mergeAndsplit_s = _np.array( 
		[ 
		ways2recombine_per_pair(
			n_nodes_per_group[g1], 
			n_nodes_per_group[g2]
			) 
		for g1, g2 in permutations(range(len(set(n2g.values()))), r = 2)
		]
	).sum()
	return float(n_mergeAndsplit_s)

def candidateGroupingRecombine(n2g):

	assert len(n2g) > 1, "There has to be more than one node to do anything"
	
	# we merge
	n_nodes_per_group_counter = _Counter(n2g.values())
	groups = _np.array(list(n2g.values()))
	# n_nodes_per_group = [n_nodes_per_group_counter[g] for g in groups]
	
	group_pairs = list(permutations(set(groups), r=2))
	group_pair_probability = _np.array( 
		[ 
		ways2recombine_per_pair(
			n_nodes_per_group_counter[g1], 
			n_nodes_per_group_counter[g2]
			) 
		for g1, g2 in group_pairs
		]
	)
	group_pair_probability =group_pair_probability/group_pair_probability.sum()
	try:
		g1,g2 = group_pairs[ _np.random.choice(list(range(group_pair_probability.shape[0])), p = group_pair_probability)]
	except:
		print(group_pair_probability.dtype)
		print(group_pair_probability.shape)
		print(group_pairs)
		print(group_pair_probability.shape[0])
		print(_np.random.choice(list(range(group_pair_probability.shape[0])), p = group_pair_probability))
		print(group_pairs[ _np.random.choice(range(group_pair_probability.shape[0]), p = group_pair_probability)])
		g1,g2 = group_pairs[ _np.random.choice(range(group_pair_probability.shape[0]), p = group_pair_probability)]
	
	candidate_n2g = { n:(g if g!=g2 else g1) for n,g in n2g.items()}
	
	# we split
	g_split = g1 
	g_new = g2
	
	toss = _np.random.randint(0,2,size = n_nodes_per_group_counter[g1] + n_nodes_per_group_counter[g2] )
	while len(set(toss)) == 1:
		toss = _np.random.randint(0,2,size = n_nodes_per_group_counter[g1] + n_nodes_per_group_counter[g2] )
	toss = list(toss)
	candidate_n2g = { n:(g if (g!=g_split) or (toss.pop() == 0) else g_new) for n,g in candidate_n2g.items()}
	return candidate_n2g

def MH_hog_detection_fixed_n_groups(
	paths,
	constraint,
	max_order,
	n_groups,
	start_node_to_group = None,
	n_iter =10_000, 
	eps = 150,
	group_alpha_0 =1,
	emissions_alpha_0 = 1
	):
	"""
		opt_order is the largest order that is eps times more likely 
		than every order smaller than it. eps = 1 means the 
		one that is the most likely is the optimal one.
		The default value of eps = 150 denotes that a "very strong" evidence
		is required for rejecting the smaller order in favour of a higher one 
		(see Kass & Raftery 1995 "Bayes Factors" Journal _npnpof the 
		American Statistical Association, Vol. 90, No. 430.
		(Jun., 1995), pp. 773-795.)
	"""

	nodes = list(paths._nodes)
	n_nodes = len(nodes)

	assert n_nodes > n_groups, "n_groups larger than the number of nodes"

	if constraint is None:
		constraint = NoConstraint(nodes)
	print("Counting paths...")
	transitionsEMS = _TransitionsEMS(max_order=max_order, constraint_for_safety=constraint)
	transitionsEMS.add_paths(paths)
	print("Paths counted.")

	node_counters = _Counter({node:transitionsEMS._stationary_transitions[0][tuple()][node] for node in nodes})

	
	def opt_order_likelihood(node_to_group):
		
		transitionsEMSclusterassignment = transitionsEMS.relabel_nodes(node_to_group)
		constraintClusterAssignment = constraint.relabel_nodes(node_to_group)
		loglh_best = -_np.inf
		for k in range(max_order+1):
			bhog = BHOG(
				k,
				group_constraint=constraintClusterAssignment,
				node_to_group=node_to_group,
				group_alpha_0= group_alpha_0,
				emissions_alpha_0=emissions_alpha_0
				)
			loglh = bhog.loglh_transitions(
				transitionsEMSclusterassignment.get_transitions_max_order(k),
				node_counters=node_counters
				)
			
			if loglh > loglh_best:
				loglh_best = loglh
				opt_order = k
		return opt_order, loglh_best

	if start_node_to_group is None:
		groups = _np.random.randint(0,n_groups, size = n_nodes)
		while len(set(groups)) != n_groups:
			groups = _np.random.randint(0,n_groups, size = n_nodes)
		node_to_group_current = dict(zip(nodes,groups))
	else:
		assert len(set(start_node_to_group.values())) == n_groups, "initial group mapping does not have the correct number of groups."
		node_to_group_current = start_node_to_group
	opt_k_current, loglh_current = opt_order_likelihood(node_to_group_current)

	loglh_best = loglh_current
	opt_k_best = opt_k_current
	node_to_group_best = _deepcopy(node_to_group_current)
	loglh_list = [loglh_current]
	for _ in tqdm(range(n_iter)):
		# make a possible new step:
		node_to_group_next = candidateGroupingRecombine(node_to_group_current)
		# evalauate the new grouping
		opt_k_next, loglh_next = opt_order_likelihood(node_to_group_next)
		# accept if better, if not, accept with probability of ration of likelihoods
		n_to_sample_new = ways2recombine(node_to_group_current)
		n_to_reverse = ways2recombine(node_to_group_next)

		if _np.random.sample()<_np.exp(loglh_next - loglh_current) * n_to_sample_new / n_to_reverse :
			node_to_group_current = _deepcopy(node_to_group_next)
			opt_k_current = opt_k_next
			loglh_current = loglh_next
			# if better than best, save.
			if loglh_next - loglh_best >=0:
				node_to_group_best = _deepcopy(node_to_group_next)
				opt_k_best = opt_k_next
				loglh_best = loglh_next
		loglh_list.append(loglh_current)
	return opt_k_best, node_to_group_best, loglh_list

def MH_hog_detection_fixed_order(
	paths,
	constraint,
	max_order,
	max_n_groups,
	start_node_to_group = None,
	n_iter =10_000, 
	eps = 150,
	group_alpha_0 =1,
	emissions_alpha_0 = 1
	):
	"""
	"""

	nodes = list(paths._nodes)
	n_nodes = len(nodes)
	if constraint is None:
		constraint = NoConstraint(nodes)

	transitionsEMS = _TransitionsEMS(max_order=max_order, constraint_for_safety=constraint)
	transitionsEMS.add_paths(paths)

	node_counters = _Counter({node:transitionsEMS._stationary_transitions[0][tuple()][node] for node in nodes})

	
	def opt_order_likelihood(node_to_group):
		
		transitionsEMSclusterassignment = transitionsEMS.relabel_nodes(node_to_group)
		constraintClusterAssignment = constraint.relabel_nodes(node_to_group)
		loglh_best = -_np.inf
		# for k in range(max_order+1):
		bhog = BHOG(
			max_order,
			group_constraint=constraintClusterAssignment,
			node_to_group=node_to_group,
			group_alpha_0= group_alpha_0,
			emissions_alpha_0=emissions_alpha_0
			)
		loglh = bhog.loglh_transitions(
			transitionsEMSclusterassignment.get_transitions_max_order(max_order),
			node_counters=node_counters
			)
		
		if loglh > loglh_best:
			loglh_best = loglh
		return loglh_best

	if start_node_to_group is None:
		node_to_group_current = {
			node: _np.random.randint(max_n_groups)
			for node in nodes
		}
	else:
		node_to_group_current = start_node_to_group
	loglh_current = opt_order_likelihood(node_to_group_current)

	loglh_best = loglh_current
	node_to_group_best = _deepcopy(node_to_group_current)
	loglh_list = [loglh_current]
	for _ in tqdm(range(n_iter)):
		# make a possible new step:
		node_to_group_next = _deepcopy(node_to_group_current)
		change_node = _np.random.choice(nodes)
		change_to_group = _np.random.randint(max_n_groups)
		while change_to_group == node_to_group_next[change_node]:
			change_to_group = _np.random.randint(max_n_groups)
		node_to_group_next[change_node] = change_to_group 
		# evalauate the new grouping
		loglh_next = opt_order_likelihood(node_to_group_next)
		# accept if better, if not, accept with probability of ration of likelihoods
		if loglh_next - loglh_current >=0:
			node_to_group_current = _deepcopy(node_to_group_next)
			loglh_current = loglh_next
			# if better than best, save.
			if loglh_next - loglh_best >=0:
				node_to_group_best = _deepcopy(node_to_group_next)
				loglh_best = loglh_next
		elif _np.random.sample()<_np.exp(loglh_next - loglh_current):
			node_to_group_current = _deepcopy(node_to_group_next)
			loglh_current = loglh_next
		loglh_list.append(loglh_current)
	return node_to_group_best, loglh_list


def hog_order_detection_fixed_groups(
    paths,
    constraint,
    max_order,
    node_to_group,
    eps = 150,
    group_alpha_0 =1,
    emissions_alpha_0 = 1
    ):
    """
    """
    assert node_to_group is not None, "node_to_group cannot be None"
    
    nodes = list(paths._nodes)
    if constraint is None:
        constraint = NoConstraint(nodes)

    transitionsEMS = _TransitionsEMS(max_order=max_order, constraint_for_safety=constraint)
    transitionsEMS.add_paths(paths)

    node_counters = _Counter({node:transitionsEMS._stationary_transitions[0][tuple()][node] for node in nodes})


    def get_orders_likelihood(node_to_group):
        
        transitionsEMSclusterassignment = transitionsEMS.relabel_nodes(node_to_group)
        constraintClusterAssignment = constraint.relabel_nodes(node_to_group)
        loglh_best = -_np.inf
        dict_orders_likelihood = dict()
        for k in range(max_order+1):
            bhog = BHOG(
                k,
                group_constraint=constraintClusterAssignment,
                node_to_group=node_to_group,
                group_alpha_0= group_alpha_0,
                emissions_alpha_0=emissions_alpha_0
                )
            loglh = bhog.loglh_transitions(
                transitionsEMSclusterassignment.get_transitions_max_order(k),
                node_counters=node_counters
                )
            dict_orders_likelihood[k] = loglh
            if loglh > loglh_best:
                loglh_best = loglh
                opt_order = k
        return dict_orders_likelihood
    return get_orders_likelihood(node_to_group)



from pathos.multiprocessing import ProcessingPool as Pool
from copy import deepcopy

def parallel_MH_chains(
        paths_train, 
        constraint, 
        start_node_to_group, 
        n_iter, 
        max_n_groups, 
        max_order, 
        n_MH, 
        n_parallel_MH,
        eps = 150,
        group_alpha_0 =1,
        emissions_alpha_0 = 1,
        end_node = None
        ):
    """
    Run Metropolis-Hastings chains in parallel batches.
    """
    def MH_hog_detection_single_node_wrapper(args):
        """Wrapper is necessary because pool.map() only accepts a single argument per function call."""
        return MH_hog_detection_single_node(*args)

    all_results = []
    full_batches, remaining_experiments = divmod(n_MH, n_parallel_MH)


    for batch in range(full_batches + (1 if remaining_experiments > 0 else 0)):
        current_batch_size = n_parallel_MH if batch < full_batches else remaining_experiments
        
        with Pool(current_batch_size) as pool:
            arguments_list = [
                (
                    deepcopy(paths_train),
                    deepcopy(constraint),
                    max_order,
                    max_n_groups,
                    deepcopy(start_node_to_group),
                    n_iter,
                    eps,
                    group_alpha_0,
                    emissions_alpha_0,
                    end_node
                )
                for _ in range(current_batch_size)
            ]
            batch_results = pool.map(MH_hog_detection_single_node_wrapper, arguments_list)
            all_results.extend(batch_results)

    assert len(all_results) == n_MH, f"Expected {n_MH} results, but got {len(all_results)}"
    return all_results