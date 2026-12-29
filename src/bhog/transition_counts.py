"""Counts of the transitions of every order that occur in paths.

Parts of this file come from "Bayesian Multi-Order Networks" by Luka V. Petrović
and Ingo Scholtes, the code of their paper "Learning the Markov Order of Paths
in Graphs" (2022): https://doi.org/10.5281/zenodo.4809434, CC BY 4.0. It was
changed since. NOTICE has the details.
"""

from collections import defaultdict as _defaultdict
from collections import Counter as _Counter
from copy import deepcopy as _deepcopy
from .constraint import Constraint as _Constraint



class Transitions(object):
	"""
		The class that injests the paths and counts the
		transitions. The transitions are then stored in 
		Counter objects.
	"""
	def __init__(self, max_order, constraint_for_safety = None):
	
		assert isinstance(max_order, int), "max_order has to be type int."
		assert max_order >= 0, "max_order has to be positive"
		self.K = max_order
	
		self._constraint = constraint_for_safety
		assert isinstance(self._constraint, _Constraint) or (self._constraint is None), "constraint has to be an instance of `Constraint` class or None"

		self._transitions = {k:_defaultdict(_Counter) for k in range(max_order+1)}
	
	def check_constraint(self, history, future):
		if self._constraint is not None:
			assert self._constraint.check(history, future), "Constraint not satisfied. " + str(history) + " " + str(future)
			assert len(history) <= self.K, "Length of history should be at most k.\nHistory: {};\nk: {}".format(history, self.K)

	def _add_transition(self, history, future, number_of_instances = 1):
		"""
			adds a transition.
		"""
		self.check_constraint(history, future)
		self._transitions[len(history)][history][future] += number_of_instances

	def add_path(self, path, number_of_instances = 1):
		"""
			All histories are saved only insofar they occur without
			anything before it, but the one of order K are saved also
			if there is something before them.

			Example:

				K = 3
				path = (1,2,3,4,5,6,7)
				histories and futures extracted are going to be:
					() 		: 1
					(1)		: 2
					(1,2)	: 3
					(1,2,3)	: 4
					(2,3,4)	: 5
					(3,4,5)	: 6
					(4,5,6)	: 7
		"""
		assert isinstance(path, tuple), "Path has to be an instance of tuple."
		for e, future in enumerate(path):
			if e<=self.K:
				history = path[:e]
			else:
				history = path[(e-self.K):e]
				assert len(history) == self.K, "Path {path};\nhist: {hist};\nK: {K};\ne: {e};".format(path = path, hist = history, K = self.K, e = e)

			self._add_transition(history, future, number_of_instances = number_of_instances)
			
				
	def add_paths(self, paths):
		"""
			injests paths object.
		"""
		# this should go with paths.iter_paths() but it would be too slow now.
		for length in paths.lengths():
			for path in paths.paths_of_length(length):
				self.add_path(path, number_of_instances = paths.path_counter(path))

	def orders(self,):
		"""
			returns the k's that are used here
		"""
		return list(range(self.K + 1))

	def iter_orders(self,):
		""" iterates through history lengths."""
		return iter(self._transitions.keys())

	def iter_hist_of_order(self,order):
		"""iterate through all histories of a specific order"""
		return iter(self._transitions[order].keys())

	def transitions_of_order(self,k):
		"""
			returns a Counter of transitions of order k
		"""
		return self._transitions[k]
		
	def get_histories(self):
		histories = []
		for k in self._transitions:
			histories = histories + list(self._transitions[k].keys())
		return histories

	# Asking for a history that does not occur must not add it.

	def get_history_counter(self, hist):
		"""
			returns the number of counts of history
		"""
		order =	len(hist)
		assert self.is_order(order), "Not an allowed order: {}, max_order = {}".format(order, self.K)
		return sum(self._transitions[order].get(hist, {}).values())
	
	def get_transition_counter(self, hist, future):
		"""
			returns the number of counts of a future continuing hist
		"""
		order =	len(hist) 
		assert self.is_order(order), "Not an allowed order: {}, max_order = {}".format(order, self.K)
		return self._transitions[order].get(hist, {}).get(future, 0)

	def get_transitions_given_hist(self,hist):
		"""returns a Counter[future] = count with futures as keys and counts as values"""
		order =	len(hist)
		assert self.is_order(order), "Not an allowed order: {}, max_order = {}".format(order, self.K)
		return self._transitions[order].get(hist, _Counter())

	def get_max_order(self):
		"""
			Maximum order of transitions that is saved.
			
		"""
		return self.K


	def is_order(self, order):
		"""checks whether something is a positive integer number smaller than K+1"""
		return isinstance(order, int) and order <= self.K and order >= 0

	def relabel_nodes(self, node_to_label): 
		"""
			takes counts of each path and transforms it, relabeling 
			each node with its group. this function will speed up the 
			fitting of the group dynamcis a lot. instead of computing 
			the counts all the time from paths, I can compute them 
			once, and then just transform them using different group maps
			
			returns new PathStatistics object

		"""
		# check whether the map acts on the whole set of nodes
		# assert set(node_to_label.keys()).issuperset(self._nodes), "Some nodes cannot be mapped with this map."

		# transform hist is a function that sends a history to a group space, 
		# using node_to_label on each node in the history.
		def transform_hist(hist): return tuple(node_to_label[node] for node in hist)
		def transform_future(future): return node_to_label[future] 

		# start fresh: 
		new_transitions = Transitions(self.K) 

		# map _start_transitions
		for k in self._transitions:
			for hist in self._transitions[k]: 
				for future in self._transitions[k][hist]: 
					new_transitions._add_transition(transform_hist(hist), transform_future(future),number_of_instances = self._transitions[k][hist][future])

		return new_transitions

	def __add__(self, transitions):
		"""
			Combines two transition objects.
			Assumes the constraints are the same.
		"""
		assert self.K == transitions.K, f"Summation fails because max_order of both `transitions` objects has to be equal to {self.K}"
		combined = _deepcopy(self)
		for k in transitions.orders():
			for hist in transitions._transitions[k]:
				combined._transitions[k][hist] += transitions._transitions[k][hist] 
		return combined
	



class TransitionsEMS(object):
	"""
		The class that injests the paths and counts the
		transitions. The transitions are then stored in 
		Counter objects.
	"""
	def __init__(self, max_order, constraint_for_safety = None):
		assert isinstance(max_order, int), "max_order has to be type int."
		assert max_order >= 0, "max_order has to be positive"
		self.K = max_order
	
		self._constraint = constraint_for_safety
		assert isinstance(self._constraint, _Constraint) or (self._constraint is None), "constraint has to be an instance of `Constraint` class or None"

		self._start_transitions = {k:_defaultdict(_Counter) for k in range(max_order)}
		self._stationary_transitions = {k:_defaultdict(_Counter) for k in range(max_order+1)}
	
	def check_constraint(self, history, future):
		if self._constraint is not None:
			assert self._constraint.check(history, future), "Constraint not satisfied. " + str(history) + " " + str(future)
			assert len(history) <= self.K, "Length of history should be at most k.\nHistory: {};\nk: {}".format(history, self.K)

	def _add_transition_start(self, history, future ,number_of_instances = 1):
		"""
			adds a transition.
		"""
		self.check_constraint(history, future)
		self._start_transitions[len(history)][history][future] += number_of_instances

	def _add_transition_stationary(self, history, future,number_of_instances = 1):
		"""
			adds a transition.
		"""
		self.check_constraint(history, future)
		self._stationary_transitions[len(history)][history][future] += number_of_instances

		
	def add_path(self, path, number_of_instances = 1):
		"""
			All histories are saved only insofar they occur without
			anything before it, but the one of order K are saved also
			if there is something before them.

			Example:

				K = 3
				path = (1,2,3,4,5,6,7)
				histories and futures extracted are going to be:
					() 		: 1
					(1)		: 2
					(1,2)	: 3
					(1,2,3)	: 4
					(2,3,4)	: 5
					(3,4,5)	: 6
					(4,5,6)	: 7
		"""
		for e, future in enumerate(path):
			if e<self.K:
				history = path[:e]
				self._add_transition_start(history, future, number_of_instances = number_of_instances)
			else:
				history = path[(e-self.K):e]
				assert len(history) == self.K, "Path {path};\nhist: {hist};\nK: {K};\ne: {e};".format(path = path, hist = history, K = self.K, e = e)
			
			for i in range(len(history)+1):
				self._add_transition_stationary(history[i:], future, number_of_instances = number_of_instances)
			
				
	def add_paths(self, paths):
		"""
			injests paths object.
		"""
		# this should go with paths.iter_paths() but it would be too slow now.
		for length in paths.lengths():
			for path in paths.paths_of_length(length):
				self.add_path(path, number_of_instances = paths.path_counter(path))

	def orders(self,):
		"""
			returns the k's that are used here
		"""
		return list(range(self.K + 1))


	def get_transitions_max_order(self,max_order):
		assert max_order <= self.K, f"max_order has to be smaller than or equal to {self.K}"
		T = Transitions(max_order)
		T._transitions = {k: _deepcopy(self._start_transitions[k]) for k in range(max_order) }
		T._transitions[max_order] = _deepcopy(self._stationary_transitions[max_order])
		return T


	def relabel_nodes(self, node_to_label): # Formerly in k_transitions
		"""
			takes counts of each path and transforms it, relabeling 
			each node with its group. this function will speed up the 
			fitting of the group dynamcis a lot. instead of computing 
			the counts all the time from paths, I can compute them 
			once, and then just transform them using different group maps
			
			returns new PathStatistics object

		"""
		# check whether the map acts on the whole set of nodes
		# assert set(node_to_label.keys()).issuperset(self._nodes), "Some nodes cannot be mapped with this map."

		# transform hist is a function that sends a history to a group space, 
		# using node_to_label on each node in the history.
		def transform_hist(hist): return tuple(node_to_label[node] for node in hist)
		def transform_future(future): return node_to_label[future] 

		# start fresh:
		# new_constraint = self._constraint.relabel_nodes(node_to_label)  
		new_transitions = TransitionsEMS(self.K) #,constraint_for_safety=new_constraint) 

		# map _start_transitions
		for k in self._start_transitions:
			for hist in self._start_transitions[k]: 
				for future in self._start_transitions[k][hist]: 
					# new_transitions._start_transitions
					new_transitions._add_transition_start(transform_hist(hist), transform_future(future),number_of_instances = self._start_transitions[k][hist][future])
		# map _stationary_transitions
		for k in self._stationary_transitions:
			for hist in self._stationary_transitions[k]:
				for future in self._stationary_transitions[k][hist]: 
					new_transitions._add_transition_stationary(transform_hist(hist), transform_future(future), number_of_instances = self._stationary_transitions[k][hist][future])

		return new_transitions

	def export_transitions(self, K):
		assert K <= self.K, f"input K cannot be larger than the max_order {self.K}"
		transitions = Transitions(K, self._constraint)
		for k in range(K):
			transitions._transitions[k] = _deepcopy(self._start_transitions[k])
		transitions._transitions[K] = _deepcopy(self._stationary_transitions[K])
		return transitions

	def __add__(self, transitions):
		"""
			Combines two transition objects.
			Assumes the constraints are the same.
		"""
		assert isinstance(transitions, TransitionsEMS), "Input transitions have to be of type TransitionsEMS"
		assert self.K == transitions.K, f"Input transition have to have max_order {self.K}"
		combined = _deepcopy(self)
		for k in transitions._start_transitions:
			for hist in transitions._start_transitions[k]:
				combined._start_transitions[k][hist] += transitions._start_transitions[k][hist] 

		for k in transitions.orders():
			for hist in transitions._stationary_transitions[k]:
				combined._stationary_transitions[k][hist] += transitions._stationary_transitions[k][hist] 

		return combined
	