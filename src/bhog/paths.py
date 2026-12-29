"""A container for paths.

Parts of this file come from "Bayesian Multi-Order Networks" by Luka V. Petrović
and Ingo Scholtes, the code of their paper "Learning the Markov Order of Paths
in Graphs" (2022): https://doi.org/10.5281/zenodo.4809434, CC BY 4.0. It was
changed since. NOTICE has the details.
"""

from collections import defaultdict as _defaultdict
from numpy.random import binomial as _binomial


def canonical_nodes(nodes):
	"""Deterministic list of `nodes`, independent of the interpreter hash seed.

	Node collections are held in sets, whose iteration order for str (and other
	hash-randomised) keys changes between processes. Anything derived from that
	order -- the random initial partition of a search, which node a proposal
	touches, the column order of a transition matrix, the node a generated path
	step maps to -- then differs run to run even for a fixed numpy seed, so
	`seed=s` is not reproducible across processes. Sorting fixes the order;
	nodes of mixed types (which cannot be compared) fall back to sorting by
	their repr.
	"""
	try:
		return sorted(nodes)
	except TypeError:
		return sorted(nodes, key=repr)


class Paths(object):
	"""
		A collection of paths. A path is a sequence of nodes; equal paths are
		stored once, with the number of times they occur. A node can be anything
		that can be a key of a dictionary.

		>>> paths = Paths([("a", "b", "c"), ("a", "b", "c"), ("b", "c")])
		>>> paths
		<Paths: 3 paths over 3 nodes>
		>>> paths.path_counter(("a", "b", "c"))
		2
	"""
	def __init__(self, paths = ()):
		self._paths =_defaultdict(lambda: _defaultdict(int))
		self._number_paths_length = _defaultdict(int)
		self._tot_number_of_paths = 0
		self._nodes = set()
		self.add_paths(paths)

	def __repr__(self):
		return f"<Paths: {self._tot_number_of_paths} paths over {len(self._nodes)} nodes>"

	@property
	def nodes(self):
		"""The nodes that occur in the paths, always in the same order."""
		return canonical_nodes(self._nodes)

	def add_path(self, path, number_of_instances_of_path=1):
		path = tuple(path)
		if len(path) == 0:
			raise ValueError("a path needs at least one node")
		if number_of_instances_of_path != 0:
			self._paths[len(path)-1][path] += number_of_instances_of_path
			self._tot_number_of_paths += number_of_instances_of_path
			self._number_paths_length[len(path)-1] += number_of_instances_of_path
			self._nodes.update(path)

	def add_paths(self, paths):
		"""
			adds every path of another Paths object, or of any other collection
			of sequences.
		"""
		if isinstance(paths, Paths):
			for p in paths.iter_paths():
				self.add_path(p, number_of_instances_of_path = paths.path_counter(p))
		else:
			for p in paths:
				self.add_path(p)

	def update_from_ngram(self, filename, splitter = ",", last_entry_frequency = False):
		"""
			adds the paths of a text file with one path per line, nodes separated
			by `splitter`. With `last_entry_frequency` the last entry of a line is
			the number of times that the path occurs.
		"""
		with open(filename, "r", encoding = "utf-8") as f:
			for line in f:
				line = line.rstrip("\r\n")
				if line == "":
					continue
				path = tuple(line.split(splitter))
				if last_entry_frequency:
					frequency = float(path[-1])
					self.add_path(path[:-1], int(frequency) if frequency.is_integer() else frequency)
				else:
					self.add_path(path)

	def total_number(self):
		return self._tot_number_of_paths
		
	# Asking for a path or a length that is not there must not add it, and the
	# order in which paths come out must not change from one process to the next.

	def path_counter(self, path):
		"""how many times the path occurs"""
		path = tuple(path)
		return self._paths.get(len(path)-1, {}).get(path, 0)

	def lengths(self):
		"""the lengths that occur; the length of a path is its number of steps"""
		return sorted(self._paths)

	def paths_of_length(self, path_length):
		"""the different paths of this length, in the order in which they were added"""
		return list(self._paths.get(path_length, ()))

	def iter_paths(self):
		"""iterates over the different paths, from short to long"""
		for length in self.lengths():
			yield from self.paths_of_length(length)
	
	def print_stats(self):
		print("total number of paths: {}".format(self._tot_number_of_paths))
		print("length | total #,  # uniques | min #, max # |")
		print("=============================================")
		for length in self.lengths():
			counts = self._paths[length].values()
			print("{:6d} | {:7.2f},  {:9.2f} | {:5.2f}, {:5.2f} |".format(
				length, sum(counts), len(counts), min(counts), max(counts)))

	def train_test_split(self, train_percentage=0.8):
		"""
			Splits the Paths object into two Paths objects, at random.
			Train set will on average get the share of paths equal to 
			`train_percentage`, a number between 0 and 1.
			returns two Paths objects
		"""
		train = Paths()
		test = Paths()
		for length in self.lengths():
			for path in self.paths_of_length(length):
				n = self.path_counter(path)
				i = _binomial(int(n), train_percentage)
				if n % 1 and _binomial(1, train_percentage):
					i += n % 1 # the fraction of a count like 2.5 stays in one piece
				if i>0:
					train.add_path(path, i)
				if n-i>0:
					test.add_path(path, n-i)
		return train, test

	def remove_path(self,path, n=1):
		"""removes `n` occurrences of the path"""
		path = tuple(path)
		leng = len(path)-1
		if n > self.path_counter(path):
			raise ValueError(f"cannot remove {n} of the {self.path_counter(path)} occurrences of {path}")

		self._paths[leng][path] -= n
		self._tot_number_of_paths -= n
		self._number_paths_length[leng] -= n
		if self._paths[leng][path] == 0:
			del self._paths[leng][path]
			if not self._paths[leng]:
				del self._paths[leng]
				del self._number_paths_length[leng]
			self._nodes = {node for p in self.iter_paths() for node in p}

	def get_visited_nodes(self):
		return self._nodes
