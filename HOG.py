from tokenize import group
from BMON import BayesMultiOrderNetwork
from transition_counts import TransitionsEMS as _TransitionsEMS


class HOG(object):
	"""
		Computes likelihood of HOGs (Higher-Order-Groups) from pathway data
	"""
	def __init__(self, paths, max_order, constraint, alpha_0 = 1, safe_mode = True):

		self._constraint = constraint
		# defines the max order that we care about
		self._max_order = max_order
		
		self._alpha_0 = alpha_0
		self.safe_mode = safe_mode
		if safe_mode:
			self._evidence = _TransitionsEMS(max_order,constraint_for_safety=constraint)
		else:
			self._evidence = _TransitionsEMS(max_order)

		self._evidence.add_paths(paths)

		

	def opt_order_bayes_factors(self, eps = 150):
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
		log_lh = {}
		for order in range(self._max_order+1):
			model = BayesMultiOrderNetwork(order, alpha_0 = self._alpha_0, constraint = self._constraint)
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

	def likelihood(self, node_to_group):
		# emission_probabilities = get_emission_probabilities(paths_lk._paths,node_to_role)

		emission_probabilities = self._evidence._stationary_transitions[0]  ():{A:n}


			# likelihood += p_nj_ck*T_roles[ix_c_hist,ix_c_future]
		return log_likelihood, group_dynamics, node_probabilities 




	def get_single_BMON(self, K):
		assert K <= self._max_order, f"input K cannot be larger than the max_order {self._max_order}"
		bmon = BayesMultiOrderNetwork(K, self._constraint, self._alpha_0, safe_mode=self.safe_mode)
		for k in range(K):
			bmon._evidence._transitions[k] = self._evidence._start_transitions[k]
		bmon._evidence._transitions[K] = self._evidence._stationary_transitions[K]
		return bmon




	def relabel_nodes(self, node_to_label): # still def from BMON
		relabeled_evidence = {k:self._evidence[k].relabel_nodes(node_to_label) for k in range(self._max_order)}
		relabeled_constraint = relabeled_evidence[min(self._evidence)]._constraint
		relabeled_model = BayesMultiOrderNetwork(
			nodes = set(node_to_label.values()),
			max_order = self._max_order, 
			alpha_0= self._alpha_0,
			constraint=relabeled_constraint, 
		)
		for k_transitions in relabeled_evidence.values():
			relabeled_model._observe_k_transitions(k_transitions)
		return relabeled_model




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