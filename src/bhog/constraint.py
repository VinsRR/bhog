"""Which transitions between nodes, or between groups, are possible.

Parts of this file come from "Bayesian Multi-Order Networks" by Luka V. Petrović
and Ingo Scholtes, the code of their paper "Learning the Markov Order of Paths
in Graphs" (2022): https://doi.org/10.5281/zenodo.4809434, CC BY 4.0. It was
changed since. NOTICE has the details.
"""

from collections import defaultdict as _defaultdict
import numpy as _np
import scipy.sparse as _sparse
from .paths import canonical_nodes as _canonical_nodes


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
		self._nodes = set(nodes)
		assert len(self._nodes) > 0, "Nodes cannot be empty."
		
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
		return _canonical_nodes(self._nodes)
		
	def degrees_of_freedom(self, order):
		"""
			computes the degrees of freedom 
			for a MON model of max_order equal `order`
		"""
		assert isinstance(order, int) and order >= 0, "Order has to be non-negative integer."	
		if type(self) is Constraint:
			N = len(self._nodes)
			return N**(order+1) - 1 # the sum of N**k * (N-1) over the orders k = 0, ..., `order`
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
		assert length >= 0
		if not up_to:
			paths = [tuple()]#self.prolong_the_paths_by_one_step([tuple()])
			#now they are of length 0. (only starting nodes)
			for i in range(length):
				paths = self.prolong_the_paths_by_one_step(paths)
			# now they are of proper length
		else:
			paths = [tuple()]
			l_p_c = [tuple()]
			# now they are of length 0.(only starting nodes)
			for i in range(length):
				l_p_c = self.prolong_the_paths_by_one_step(l_p_c)
				paths = paths + l_p_c
			# now they are of proper length
		return paths


	def iterate_possible_histories(self,order):
		# if order == 0:
		# 	return [tuple()]
		# if order == 1:
		# 	return {(v,) for v in self._nodes}
		return self.all_paths_of_length(order) 
	
	def adjacency_matrix(self, order, node_to_index= None):
		"""From row index to column index"""
		assert order == 1, "Not implemented for order != 1."
		if node_to_index is None:
			node_to_index = {node:e for e, node in enumerate(_canonical_nodes(self._nodes))}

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
		value = _np.repeat(1, len(node_from))
		shape = (len(node_to_index), len(node_to_index))
		A = _sparse.csr_matrix((value, (node_from, node_to)), shape=shape)
		return A, node_to_index

	def relabel_nodes(self, node_to_label):
		raise NotImplementedError("only NoConstraint and NetworkConstraint can be relabeled")


class NoConstraint(Constraint):
	"""
		NoConstraints puts no constraints on which edges can occur;
		it is equivalent to a fully connected network constraint
	"""
	def __init__(self,nodes, mode = "safe"):
		Constraint.__init__(self, nodes, mode = mode)

	def relabel_nodes(self, node_to_label):
		assert set(node_to_label) == set(self._nodes), f"mismatch {set(node_to_label)} {set(self._nodes)}"
		new_constraint = NoConstraint(nodes = set(node_to_label.values()), mode = self._mode)
		return new_constraint



class NetworkConstraint(Constraint):
	"""
		Only transitions along the edges of a directed network are possible.
		`edges` are pairs (source, target).
	"""
	def __init__(self, nodes, edges, mode = "safe"):
		Constraint.__init__(self, nodes, mode = mode)

		# keep a copy without duplicates: `edges` may be an iterator, and what
		# is computed from the edges must not depend on the order of a set
		self._edges = tuple(dict.fromkeys((s, t) for s, t in edges))
		self._successors = _defaultdict(set)
		for s, t in self._edges:
			assert self._basic_transition((s,), t)
			self._successors[s].add(t)

	def check(self, hist, future):
		assert self._basic_transition(hist, future)
		if hist == tuple():
			return True
		else:
			return future in self._successors.get(hist[-1], ())

	def future_of(self, hist):
		assert self._valid_history(hist)
		if hist == tuple():
			return _canonical_nodes(self._nodes)
		else:
			return _canonical_nodes(self._successors.get(hist[-1], ()))

	def relabel_nodes(self, node_to_label):
		new_edges = [(node_to_label[source],node_to_label[target]) for source,target in self._edges]
		new_constraint = NetworkConstraint(nodes = set(node_to_label.values()), edges = new_edges, mode = self._mode)
		return new_constraint

	def __eq__(self,other_contraint):
		if isinstance(other_contraint, NetworkConstraint):
			return (self._nodes == other_contraint._nodes) and (set(self._edges) == set(other_contraint._edges))
		else:
			return False


