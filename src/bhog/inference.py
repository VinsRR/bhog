"""Fast searches for the groups.

The searches in hogdynamics.py compute the likelihood of every partition from
scratch. But a move changes the group of only one node, and most counts stay as
they are. IncrementalHOGScorer keeps the counts and updates those that a move
changes. The likelihood is the same.
"""

from collections import defaultdict as _defaultdict
from functools import lru_cache as _lru_cache

import numpy as _np
from scipy.special import loggamma as _log_gamma
from tqdm import tqdm

from .constraint import NetworkConstraint as _NetworkConstraint
from .constraint import NoConstraint as _NoConstraint
from .paths import canonical_nodes as _canonical_nodes
from .transition_counts import TransitionsEMS as _TransitionsEMS


# smaller differences between log-likelihoods are rounding errors
_ROUNDING = 1e-9


def _log_rise(a, n):
	"""log(Gamma(a + n) / Gamma(a))"""
	return float(_log_gamma(a + n) - _log_gamma(a)) if n else 0.0


class IncrementalHOGScorer(object):
	"""
		The log-likelihood of a partition, updated when a node moves to another group.

		For a model of order k it is

			start_0 + ... + start_{k-1} + stationary_k + emissions

		where start_i is about the transitions at the start of the paths, which have
		only i nodes before them, and stationary_k about those with a history of k
		nodes (see TransitionsEMS). With r(a, n) = log(Gamma(a + n) / Gamma(a)), each
		of these terms is a sum over the histories h, which are sequences of groups:

			sum_h [ sum_f r(alpha, n_hf) - r(alpha F_h, n_h) ]

			n_hf	how often group f follows h
			n_h 	the sum of n_hf over f
			F_h 	the number of groups that can follow h: all groups in use or, on
					a network, those with an edge from the last group of h

		The emissions have the same form, with groups in the place of histories and
		nodes in the place of f.
	"""
	def __init__(self, paths, nodes, max_order, node_to_group,
				 group_alpha_0 = 1, emissions_alpha_0 = 1, constraint = None):
		assert constraint is None or isinstance(constraint, (_NoConstraint, _NetworkConstraint)), \
			"constraint has to be None, a NoConstraint or a NetworkConstraint"
		self.K = int(max_order)
		self.nodes = list(nodes)
		self.g = dict(node_to_group)
		self._group_alpha_0 = float(group_alpha_0)
		self._emissions_alpha_0 = float(emissions_alpha_0)
		self._r = _lru_cache(maxsize=None)(_log_rise)

		counts = _TransitionsEMS(max_order=self.K)
		counts.add_paths(paths)
		self._visits = counts._stationary_transitions[0][tuple()]
		self._is_network = isinstance(constraint, _NetworkConstraint)
		edges = constraint._edges if self._is_network else ()
		if self._is_network:
			self._check_network(edges, counts)

		# all transitions between nodes, and those that each node takes part in
		transitions = [
			((name, order), history, future, count)
			for name, by_order in (("start", counts._start_transitions),
								   ("stationary", counts._stationary_transitions))
			for order in by_order
			for history, futures in by_order[order].items()
			for future, count in futures.items()]
		self._transitions_of = _defaultdict(list)
		for transition in transitions:
			_, history, future, _ = transition
			for node in {*history, future}:
				self._transitions_of[node].append(transition)
		self._edges_of = _defaultdict(list)
		for edge in edges:
			for node in set(edge):
				self._edges_of[node].append(edge)

		# the counts behind the terms, for the groups
		self._term_names = [("start", order) for order in range(self.K)] \
			+ [("stationary", order) for order in range(self.K + 1)]
		self.size = {}							# group -> number of nodes
		self._visits_of_group = {}				# group -> number of visits
		self._n_hf = {}							# (term, h, f) -> n_hf
		self._n_h = {}							# (term, h) -> n_h
		self._edges = {}						# (group, group) -> number of edges
		self._n_futures = {}					# last group of h -> F_h; None: all groups in use
		self._histories = _defaultdict(dict)	# (term, last group) -> {n_h: number of histories}
		self._sums = {}							# (term, last group) -> sum of r(alpha F_h, n_h)
		self._terms = {}						# term -> its value

		self.last_move = []
		self._terms["emissions"] = sum(
			self._r(self._emissions_alpha_0, self._visits[node]) for node in self.nodes)
		n_hf, n_edges = _defaultdict(int), _defaultdict(int)
		self._count(transitions, edges, 1, n_hf, n_edges)
		self._update([(self.g[node], 1, self._visits[node]) for node in self.nodes], n_hf, n_edges)

	def _check_network(self, edges, counts):
		"""A network that does not fit the paths would give a meaningless score."""
		unvisited = {node for edge in edges for node in edge} - set(self.nodes)
		if unvisited:
			raise ValueError(
				f"no path visits {len(unvisited)} nodes of the network constraint, such as "
				f"{_canonical_nodes(unvisited)[0]!r}: leave them out, they cannot get a group")
		if self.K > 0:
			edges = set(edges)
			for (source,), targets in counts._stationary_transitions[1].items():
				for target in targets:
					if (source, target) not in edges:
						raise ValueError(f"a path goes from {source!r} to {target!r}, "
										 f"but the network constraint has no such edge")

	def score(self):
		"""The most likely order and its log-likelihood."""
		loglh = self.per_order_loglh()
		best = max(loglh)
		return loglh.index(best), best

	def per_order_loglh(self):
		"""The log-likelihood of every order from 0 to max_order."""
		loglh = []
		shared = self._terms["emissions"]
		for order in range(self.K + 1):
			loglh.append(shared + self._terms.get(("stationary", order), 0))
			shared += self._terms.get(("start", order), 0)
		return loglh

	def move_and_score(self, node, group):
		"""Moves a node to another group. Returns the same as score()."""
		old_group = self.g[node]
		assert group != old_group, "the node is in this group already"
		transitions, edges = self._transitions_of[node], self._edges_of[node]
		visits = self._visits[node]
		n_hf, n_edges = _defaultdict(int), _defaultdict(int)

		self.last_move = []
		self._count(transitions, edges, -1, n_hf, n_edges)
		self._set(self.g, node, group)
		self._count(transitions, edges, 1, n_hf, n_edges)
		self._update([(old_group, -1, -visits), (group, 1, visits)], n_hf, n_edges)
		return self.score()

	def undo(self, moves = None):
		"""
			Takes back the last move, or a list of moves. A move is given by the value
			of `last_move` right after it.
		"""
		for changes in reversed([self.last_move] if moves is None else moves):
			for table, key, old in reversed(changes):
				if old is None:
					table.pop(key, None)
				else:
					table[key] = old

	def conditional_scores(self, node, groups):
		"""The log-likelihood with the node in each of the groups. Leaves the node where it is."""
		loglh = []
		for group in groups:
			if group == self.g[node]:
				loglh.append(self.score()[1])
			else:
				loglh.append(self.move_and_score(node, group)[1])
				self.undo()
		return _np.array(loglh)

	def groups_in_use(self):
		return [group for group, size in self.size.items() if size > 0]

	def _set(self, table, key, value):
		"""Changes an entry and notes the old one, for undo()."""
		self.last_move.append((table, key, table.get(key)))
		table[key] = value

	def _add(self, table, key, number):
		"""Adds to an entry. Returns the old and the new value."""
		old = table.get(key, 0)
		new = old + number
		self._set(table, key, new)
		if new == 0:
			del table[key]
		return old, new

	def _count(self, transitions, edges, sign, n_hf, n_edges):
		"""Adds transitions and edges between nodes to those between their groups."""
		g = self.g
		for term, history, future, count in transitions:
			n_hf[term, tuple([g[node] for node in history]), g[future]] += sign * count
		for source, target in edges:
			n_edges[g[source], g[target]] += sign

	def _update(self, groups, n_hf, n_edges):
		"""
			Adds changes to the counts, and updates the terms. `groups` are tuples of a
			group, its new nodes and its new visits.
		"""
		r, alpha = self._r, self._group_alpha_0
		change = _defaultdict(float)
		new_n_futures = {}		# used as a set that keeps its order

		for group, nodes, visits in groups:
			old, old_visits = self.size.get(group, 0), self._visits_of_group.get(group, 0)
			self._set(self.size, group, old + nodes)
			self._set(self._visits_of_group, group, old_visits + visits)
			change["emissions"] += r(self._emissions_alpha_0 * old, old_visits) \
				- r(self._emissions_alpha_0 * (old + nodes), old_visits + visits)
			if old == 0 or old + nodes == 0:
				self._add(self._n_futures, None, nodes)
				new_n_futures[None] = True

		for (source, target), n in n_edges.items():
			if n != 0:
				old, new = self._add(self._edges, (source, target), n)
				if old == 0 or new == 0:
					self._add(self._n_futures, source, 1 if old == 0 else -1)
					new_n_futures[source] = True

		n_h = _defaultdict(int)
		for (term, history, future), n in n_hf.items():
			if n != 0:
				old, new = self._add(self._n_hf, (term, history, future), n)
				change[term] += r(alpha, new) - r(alpha, old)
				n_h[term, history] += n

		for (term, history), n in n_h.items():
			if n != 0:
				last = history[-1] if self._is_network and history else None
				histories = self._histories[term, last]
				old, new = self._add(self._n_h, (term, history), n)
				if old != 0:
					self._add(histories, old, -1)
				if new != 0:
					self._add(histories, new, 1)
				if last not in new_n_futures:
					a = alpha * self._n_futures[last]
					difference = r(a, new) - r(a, old)
					self._add(self._sums, (term, last), difference)
					change[term] -= difference

		# where F_h has changed, all histories count
		for last in new_n_futures:
			a = alpha * self._n_futures.get(last, 0)
			for term in self._term_names:
				if (term, last) in self._histories:
					new = sum(m * r(a, n) for n, m in self._histories[term, last].items())
					change[term] -= new - self._sums.get((term, last), 0)
					self._set(self._sums, (term, last), new)

		for term, difference in change.items():
			self._set(self._terms, term, self._terms.get(term, 0) + difference)


def _start_search(paths, constraint, max_order, max_n_groups, start_node_to_group,
				  group_alpha_0, emissions_alpha_0, seed):
	"""The scorer with the starting partition, and the random numbers of a search."""
	rng = _np.random if seed is None else _np.random.RandomState(seed)
	nodes = _canonical_nodes(paths._nodes)
	if start_node_to_group is None:
		start = {node: rng.randint(max_n_groups) for node in nodes}
	else:
		start = {node: start_node_to_group[node] for node in nodes}
		wrong = set(start.values()) - set(range(max_n_groups))
		if wrong:
			raise ValueError(f"the groups of the starting partition must be numbers from 0 to "
							 f"{max_n_groups - 1}, not {_canonical_nodes(wrong)}")
		start = {node: int(group) for node, group in start.items()}
	scorer = IncrementalHOGScorer(paths, nodes, max_order, start, group_alpha_0 = group_alpha_0,
								  emissions_alpha_0 = emissions_alpha_0, constraint = constraint)
	return scorer, rng


def MH_hog_detection_incremental(
	paths,
	constraint,
	max_order,
	max_n_groups,
	start_node_to_group = None,
	n_iter = 10_000,
	group_alpha_0 = 1,
	emissions_alpha_0 = 1,
	seed = None,
	progress = False
	):
	"""
		Metropolis-Hastings moves of single nodes. The same search as
		MH_hog_detection, which visits the same partitions from the same seed, but
		much faster.

		Uses the global random state of numpy, or its own if a `seed` is given.
		Returns the most likely order of the best partition, that partition, and
		the log-likelihood after every step.
	"""
	scorer, rng = _start_search(paths, constraint, max_order, max_n_groups, start_node_to_group,
								group_alpha_0, emissions_alpha_0, seed)
	nodes = scorer.nodes
	opt_k_best, loglh_best = scorer.score()
	node_to_group_best = dict(scorer.g)
	loglh_current = loglh_best
	loglh_list = [loglh_current]
	if max_n_groups < 2:
		n_iter = 0 # there is no other group to move to
	for _ in tqdm(range(n_iter), disable = not progress):
		change_node = nodes[rng.randint(len(nodes))]
		change_to_group = rng.randint(max_n_groups)
		while change_to_group == scorer.g[change_node]:
			change_to_group = rng.randint(max_n_groups)

		opt_k_next, loglh_next = scorer.move_and_score(change_node, change_to_group)
		# accept if better, if not, accept with the ratio of the likelihoods
		if loglh_next >= loglh_current - _ROUNDING:
			loglh_current = loglh_next
			if loglh_next >= loglh_best:
				opt_k_best, loglh_best = opt_k_next, loglh_next
				node_to_group_best = dict(scorer.g)
		elif rng.random_sample() < _np.exp(loglh_next - loglh_current):
			loglh_current = loglh_next
		else:
			scorer.undo()
		loglh_list.append(loglh_current)
	return opt_k_best, node_to_group_best, loglh_list


def _draw_group(scorer, node, groups, temperature, rng):
	"""
		Moves a node to one of the groups, drawn with probabilities proportional to
		likelihood ** (1 / temperature). Returns whether it is a new group.
	"""
	loglh = scorer.conditional_scores(node, groups)
	p = _np.exp((loglh - loglh.max()) / temperature)
	group = groups[rng.choice(len(groups), p = p / p.sum())]
	if group == scorer.g[node]:
		return False
	scorer.move_and_score(node, group)
	return True


def _split(scorer, group, new_group, n_sweeps, temperature, rng):
	"""
		Moves about half of the nodes of a group to a new group. Then every node
		draws one of the two, `n_sweeps` times. Returns the moves.
	"""
	nodes = [node for node in scorer.nodes if scorer.g[node] == group]
	moves = []
	for node in nodes:
		if rng.random_sample() < 0.5:
			scorer.move_and_score(node, new_group)
			moves.append(scorer.last_move)
	for _ in range(n_sweeps):
		rng.shuffle(nodes)
		for node in nodes:
			if _draw_group(scorer, node, [group, new_group], temperature, rng):
				moves.append(scorer.last_move)
	return moves


def _merge(scorer, group, other):
	"""Moves all nodes of a group to another one. Returns the moves."""
	moves = []
	for node in [node for node in scorer.nodes if scorer.g[node] == group]:
		scorer.move_and_score(node, other)
		moves.append(scorer.last_move)
	return moves


def merge_split_hog_detection(
	paths,
	constraint,
	max_order,
	max_n_groups,
	start_node_to_group = None,
	n_rounds = 12,
	node_temperature = 0.2,
	split_temperature = 1,
	split_sweeps = 3,
	merge_sample = 4,
	group_alpha_0 = 1,
	emissions_alpha_0 = 1,
	seed = None,
	progress = False
	):
	"""
		A search that also splits and merges groups. Single nodes rarely get from
		one good partition to another, because the partitions in between are bad.

		Every round has three parts:

			1. Every node draws one of the groups in use, at `node_temperature`.
			2. Every group is split in two, if that is better: a random half gets a
			   new group, and then the nodes draw one of the two groups, in
			   `split_sweeps` sweeps at `split_temperature`.
			3. Every group is merged into another one, if that is better: into the
			   best of up to `merge_sample` random groups.

		The defaults are the settings of the paper.

		Uses the global random state of numpy, or its own if a `seed` is given.
		Returns the most likely order of the best partition, that partition, and
		the log-likelihood along the way.
	"""
	scorer, rng = _start_search(paths, constraint, max_order, max_n_groups, start_node_to_group,
								group_alpha_0, emissions_alpha_0, seed)
	opt_k_best, loglh_best = scorer.score()
	node_to_group_best = dict(scorer.g)
	loglh_list = [loglh_best]

	def note_partition():
		nonlocal opt_k_best, loglh_best, node_to_group_best
		opt_k, loglh = scorer.score()
		if loglh > loglh_best:
			opt_k_best, loglh_best = opt_k, loglh
			node_to_group_best = dict(scorer.g)
		loglh_list.append(loglh)

	for _ in tqdm(range(n_rounds), disable = not progress):
		nodes = list(scorer.nodes)
		rng.shuffle(nodes)
		groups = scorer.groups_in_use()
		for node in nodes:
			_draw_group(scorer, node, groups, node_temperature, rng)
			note_partition()

		for group in scorer.groups_in_use():
			free = [label for label in range(max_n_groups) if scorer.size.get(label, 0) == 0]
			if scorer.size[group] < 2 or not free:
				continue
			_, loglh = scorer.score()
			moves = _split(scorer, group, free[0], split_sweeps, split_temperature, rng)
			if scorer.score()[1] <= loglh + _ROUNDING:
				scorer.undo(moves)
			note_partition()

		for group in scorer.groups_in_use():
			others = [other for other in scorer.groups_in_use() if other != group]
			if scorer.size[group] == 0 or not others:
				continue
			if len(others) > merge_sample:
				others = rng.choice(others, merge_sample, replace = False).tolist()
			best, (_, loglh) = None, scorer.score()
			for other in others:
				moves = _merge(scorer, group, other)
				if scorer.score()[1] > loglh + _ROUNDING:
					best, (_, loglh) = other, scorer.score()
				scorer.undo(moves)
			if best is not None:
				_merge(scorer, group, best)
			note_partition()

	return opt_k_best, node_to_group_best, loglh_list


def order_by_bayes_factor(per_order_loglh, eps = 150):
	"""
		The largest order that is `eps` times more likely than every smaller one,
		from the log-likelihood of every order. See opt_order_bayes_factors.
	"""
	opt_order = 0
	for order in range(1, len(per_order_loglh)):
		if per_order_loglh[order] >= max(per_order_loglh[:order]) + _np.log(eps):
			opt_order = order
	return opt_order
