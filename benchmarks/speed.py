"""How much faster is the score that is updated than the score that is recomputed?

Both Metropolis-Hastings searches start from the same seed, so they visit the same
partitions. The paths are generated. As in data about contacts between people, there
is one long path for every node.

    python benchmarks/speed.py
"""

import time

import numpy as np

from bhog import BHOG, MH_hog_detection, MH_hog_detection_incremental, NoConstraint


def generated_paths(n_nodes, n_groups=4, length=200):
    np.random.seed(0)
    groups = {node: node % n_groups for node in range(n_nodes)}
    model = BHOG(2, NoConstraint(range(n_groups)), groups, group_alpha_0=0.3).sample_hog()
    return model.generate_paths(n_nodes, length)


def seconds_per_move(search, paths, max_order, n_moves):
    start = time.perf_counter()
    _, _, trace = search(paths, None, max_order, 8, n_iter=n_moves, seed=1)
    return (time.perf_counter() - start) / n_moves, trace


if __name__ == "__main__":
    print("nodes  max. order  recomputed (ms)  updated (ms)  times faster  same results")
    for n_nodes, max_order in [(50, 2), (100, 2), (200, 2), (100, 3)]:
        paths = generated_paths(n_nodes)
        slow, trace = seconds_per_move(MH_hog_detection, paths, max_order, 60)
        fast, _ = seconds_per_move(MH_hog_detection_incremental, paths, max_order, 1000)
        _, same_moves = seconds_per_move(MH_hog_detection_incremental, paths, max_order, 60)
        print(f"{n_nodes:5d}  {max_order:10d}  {1000 * slow:15.2f}  {1000 * fast:12.3f}"
              f"  {slow / fast:12.0f}  {np.allclose(trace, same_moves, rtol=0, atol=1e-6)}")
