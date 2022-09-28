from copy import deepcopy
from collections import defaultdict as _defaultdict
from itertools import combinations_with_replacement



class Constraint():
	"""
		The function of this class is to define when a future could follow a history.
	"""
	def __init__(self, nodes, mode = "safe"):
		"""
			mode can be "performance" or "safe". Safe mode will check every time 
			whether all nodes mentioned in history or future are among nodes.
			Performance mode will skip this test.

		"""
		assert len(nodes) > 0, "Nodes cannot be empty."
		self._nodes = set(nodes)
		
		assert mode in ["safe", "performance"]
		self._mode = mode

	def check(self, hist, future):
		"""
			Check the history/future pair.
		"""
		assert self._basic_transition(hist, future)
		return True

	def future_of(self, hist):
		"""
			returns list of possible futures.
		"""
		assert self._valid_history(hist)
		# We use the fact that it is a list in degrees of freedom.
		return list(self._nodes)
		
	def degrees_of_freedom(self, order):
		"""
			computes the degrees of freedom 
			for a MON model of max_order equal `order`
		"""
		assert isinstance(order, int) and order >= 0, "Order has to be non-negative integer."	
		if type(self) == Constraint:
			N = len(self._nodes)
			return N**order * (N-1)
		else:
			return self._degrees_of_freedom_given_hist(tuple(), order)

	def _degrees_of_freedom_given_hist(self, hist, order):
		"""
			computes (recursively) the degrees 
			of freedom for a model of order up 
			to `order` that govern the future of
			a history `hist`.
		"""
		possibilities = self.future_of(hist)
		if possibilities != []:
			dof = len(possibilities) - 1
			if order == len(hist):
				return dof 
			else:
				return dof + sum([self._degrees_of_freedom_given_hist((*hist, node), order) 
								  for node in possibilities])
		else:
			return 0

	def _valid_history(self, hist):
		if self._mode == "safe":
			assert isinstance(hist, tuple), "Parameter hist has to be an instance of tuple."
			assert all([x in self._nodes for x in hist]) or (hist in self._nodes), "Encountered node in history {} which is not an element of nodes \n {}".format(hist, self._nodes ) 
		return True

	def _valid_future(self, future):
		if self._mode == "safe":
			assert future in self._nodes, "Future {} is not an element of nodes.".format(future)
		return True

	def _basic_transition(self, hist, future):
		"""
			In safe mode, returns error if:
				1. _path_end is in the history.
				2. future is neither _path_end nor in the _nodes.
		"""
		assert self._valid_future(future)
		assert self._valid_history(hist)
		return True

	def prolong_the_paths_by_one_step(self, paths):
		"""
			Output is the list of paths that is obtained by prolonging every path from the set `paths`.
		"""
		new_paths = list()
		for path in paths:
			for future in self.future_of(path):
				new_paths.append(path+(future,))
		return new_paths

	def all_paths_of_length(self, length, up_to=False):
		"""
			returns all possible paths of order (up to) some length
		"""
		assert length > 0

		if not up_to:
			paths = self.prolong_the_paths_by_one_step([tuple()])
			#now they are of length 0. (only starting nodes)
			for i in range(length):
				paths = self.prolong_the_paths_by_one_step(paths)
			# now they are of proper length
		else:
			l_p_c = self.prolong_the_paths_by_one_step(paths)
			paths = self.prolong_the_paths_by_one_step(paths)
			# now they are of length 0.(only starting nodes)
			for i in range(length):
				l_p_c = self.prolong_the_paths_by_one_step(l_p_c)
				paths = paths + l_p_c
			# now they are of proper length
		return paths


	def iterate_possible_histories(self,order):
		if order == 1:
			return {(v,) for v in self._nodes}
		# if order == 2:
		# 	return self._edges
		return self.all_paths_of_length(order-1) 
	
	def adjacency_matrix(self, order, node_to_index= None):
		"""From row index to column index"""
		assert order == 1, "Not implemented for order != 1."
		if node_to_index is None:
			node_to_index = {node:e for e, node in enumerate(self._nodes)}

		node_to = []
		node_from = []
		value = []
		for hist in self.iterate_possible_histories(order):
			for future in self.future_of(hist):
				#should be HON node
				node_1 = hist[0] 
				#should be HON node
				node_2 = future 

				node_from.append(node_to_index[node_1])
				node_to.append(  node_to_index[node_2])
		value = np.repeat(1, len(node_from))
		shape = (len(node_to_index), len(node_to_index))
		A = _sparse.coo_matrix((value, (node_from, node_to)), shape=shape).tocsr()
		return A, node_to_index

	def relabel_nodes(self, node_to_label):
		assert False, "Not implemented. Exists only for instances of 'NetworkConstraint'"




class NetworkConstraint(Constraint):
	"""Network Constraint Class"""
	def __init__(self, nodes, edges, mode = "safe"):
		Constraint.__init__(self, nodes, mode = mode)

		self._edges = edges
		self._successors = _defaultdict(set)
		for s, t in edges:
			assert self._basic_transition((s,), t)
			self._successors[s].add(t)

	def check(self, hist, future):
		assert self._basic_transition(hist, future)
		if hist == tuple():
			return True
		else:
			return future in self._successors[hist[-1]]

	def future_of(self, hist):
		assert self._valid_history(hist)
		if hist == tuple():
			return list(self._nodes)
		else:
			return list(self._successors[hist[-1]])

	# def iterate_possible_histories_network(self,order):
	# 	if order == 1:
	# 		return self._nodes
	# 	if order == 2:
	# 		return self._edges
	# 	else:
	# 		return k_plus_dk_null_topology(self._edges, order - 2)


	def relabel_nodes(self, node_to_label):
		new_edges = set()
		for source,target in self._edges:
			new_edges.add((node_to_label[source],node_to_label[target]))
		new_constraint = NetworkConstraint(nodes = set(node_to_label.values()), edges = new_edges)
		return new_constraint

	def __eq__(self,other_contraint):
		if isinstance(other_contraint, NetworkConstraint):
			return (self._nodes == other_contraint._nodes) and (self._edges == other_contraint._edges)
		else:
			return False


# def k_plus_dk_null_topology(k_paths,dk):
# 	e_prev = k_paths
# 	for _ in range(dk):
# 		e_next = []
# 		for i in range(len(e_prev)):
# 			e1 = e_prev[i]
# 			for j in range(len(e_prev)):
# 				e2 = e_prev[j]
# 				if e1[1:] == e2[0:-1]:
# 					e_next.append(e1 + (e2[-1],))
# 		e_prev = e_next
# 	return e_next

