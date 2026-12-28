"""Small synthetic path sets, shared by the tests."""

import numpy as np

from bhog import Paths

GROUPS = {f"{group}{i}": "xyz".index(group) for group in "xyz" for i in range(4)}


def hidden_order_paths(n_paths=100, length=10, strength=0.9, seed=0):
    """Paths over the 12 nodes of GROUPS, with groups that only memory reveals.

    With probability `strength` the next group is the sum (modulo 3) of the last
    two; otherwise it is random. Seen one step at a time every group follows
    every group equally often, so a first-order model cannot find the groups.
    """
    rng = np.random.default_rng(seed)
    paths = Paths()
    for _ in range(n_paths):
        groups = [int(g) for g in rng.integers(3, size=2)]
        while len(groups) < length:
            if rng.random() < strength:
                groups.append((groups[-1] + groups[-2]) % 3)
            else:
                groups.append(int(rng.integers(3)))
        paths.add_path(tuple(f"{'xyz'[g]}{rng.integers(4)}" for g in groups))
    return paths


def walks_on_graph(n_nodes=14, out_degree=3, n_paths=60, length=8, seed=0):
    """Random walks on a sparse directed graph. Returns the paths and the edges."""
    rng = np.random.default_rng(seed)
    successors = {
        node: sorted(int(t) for t in rng.choice(n_nodes, out_degree, replace=False))
        for node in range(n_nodes)
    }
    paths = Paths()
    for _ in range(n_paths):
        path = [int(rng.integers(n_nodes))]
        while len(path) < length:
            path.append(successors[path[-1]][rng.integers(out_degree)])
        paths.add_path(tuple(path))
    return paths, [(s, t) for s in successors for t in successors[s]]


def same_partition(a, b):
    """True if two groupings are equal up to the names of the groups."""
    pairs = {(a[node], b[node]) for node in a}
    return set(a) == set(b) and len(pairs) == len(set(a.values())) == len(set(b.values()))
