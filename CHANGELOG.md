# Changelog

## 0.1.0 (unreleased)

The first release. [HISTORY.md](HISTORY.md) tells how the code got here. This list
compares it with the code that the experiments in version 2 of the paper use (tag
`arxiv-v2`). On three data sets of the paper, both find the same groups and the same order
from the same seeds.

### Added

- `fit_bhog` takes any collection of sequences, and `Paths` can be built from one.
- Every random search takes a `seed`. It then leaves the global random state of NumPy alone.
- `Paths.nodes`, the nodes in a fixed order.
- An error if the network does not fit the paths, or if a starting partition has groups that
  do not exist.

### Changed

- `fit_bhog` selects the order by Bayes factors, as the paper does, and not by the highest
  likelihood. `eps=1` brings the old behavior back.
- `fit_bhog` numbers the groups from 0.
- `next_step_distribution` returns a dictionary, unless it is given `node_to_index`.
- `merge_split_hog_detection` starts from the settings of the paper: 12 rounds, and Gibbs
  sweeps over the groups in use.
- Results do not depend on the hash seed of the Python process.
- No progress bars unless `progress=True`.
- scikit-learn is not needed any more.

### Fixed

- Models of order 0 can generate paths.
- Generated nodes keep their type, and nodes of any type work in all searches.
- `exhaustive_hog_detection` scores every partition, and each one once.
- `NetworkConstraint` accepts an iterator of edges. Before, the score became infinite.
- The searches handle a single group, and a maximum order of 0 on a network.
- Files are read correctly if the last line has no line end, or if there are empty lines.
- Asking for a path that is not there does not add it, and the last copy of a path can be
  removed.
- `Paths.iter_paths()` works.
- Transition counts of all orders can be added.
- Generated paths end where nothing can follow.

### Removed

- Options that the paper does not use: a prior over partitions, a weight and a shared base
  for the emissions, and splits refined over all groups.
- `infer_bhog`, another name for `fit_bhog`.
- `Paths.update_from_list`: use `add_paths`.
- The argument `eps` of the searches, which had no effect. `fit_bhog` and
  `order_by_bayes_factor` have one that works.
- Helpers that nothing used.
