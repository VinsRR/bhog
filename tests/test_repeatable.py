"""The same seed gives the same result, in every process."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from data import hidden_order_paths

from bhog import (
    MH_hog_detection,
    MH_hog_detection_incremental,
    fit_bhog,
    gibbs_hog_detection,
    merge_split_hog_detection,
)

SCRIPT = """
import numpy as np
from data import hidden_order_paths, walks_on_graph
from bhog import *

paths = hidden_order_paths(n_paths=30)
hog, groups, order, info = fit_bhog(paths, 2, 5, seeds=1, n_rounds=4, return_info=True)
print(groups, order, info["per_order_loglh"], next_step_distribution(hog, ("x0", "y1")))
print(gibbs_hog_detection(paths, None, 2, 4, n_sweeps=2, seed=3)[1:])

numbered, edges = walks_on_graph(n_paths=20)
walks = Paths([tuple(f"n{node}" for node in path) for path in numbered.iter_paths()])
network = NetworkConstraint(walks.nodes, [(f"n{s}", f"n{t}") for s, t in edges
                                          if {f"n{s}", f"n{t}"} <= set(walks.nodes)])
print(merge_split_hog_detection(walks, network, 2, 5, n_rounds=3, seed=3))
np.random.seed(3)
print(sorted(BHOG(2, NoConstraint("xyz"), {"a": "x", "b": "y", "c": "z"})
             .sample_hog().generate_paths(5, 5)._paths[4]))
"""


def test_result_does_not_depend_on_the_process():
    here = Path(__file__).parent
    path = os.pathsep.join([str(here), *(p for p in sys.path if p)])
    runs = [
        subprocess.Popen([sys.executable, "-c", SCRIPT], stdout=subprocess.PIPE, text=True,
                         env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": path})
        for seed in ("0", "1", "42")
    ]
    outputs = [run.communicate()[0] for run in runs]
    assert all(run.returncode == 0 for run in runs)
    assert outputs[0] and outputs[0] == outputs[1] == outputs[2]


@pytest.mark.parametrize("search, settings", [
    (MH_hog_detection, {"n_iter": 20}),
    (MH_hog_detection_incremental, {"n_iter": 20}),
    (gibbs_hog_detection, {"n_sweeps": 2}),
    (merge_split_hog_detection, {"n_rounds": 2}),
])
def test_seed_of_a_search(search, settings):
    paths = hidden_order_paths(n_paths=20)
    before = np.random.get_state()[1].tolist(), np.random.get_state()[2]
    first = search(paths, None, 2, 4, seed=5, **settings)
    assert (np.random.get_state()[1].tolist(), np.random.get_state()[2]) == before
    assert search(paths, None, 2, 4, seed=5, **settings) == first
    assert search(paths, None, 2, 4, seed=6, **settings)[2] != first[2]
    # the global random state gives the same search when it is seeded alike
    np.random.seed(5)
    assert search(paths, None, 2, 4, **settings) == first


def test_fit_leaves_the_random_state_alone():
    before = np.random.get_state()[1].tolist(), np.random.get_state()[2]
    fit_bhog(hidden_order_paths(n_paths=20), 1, 3, seeds=2, n_rounds=2)
    assert (np.random.get_state()[1].tolist(), np.random.get_state()[2]) == before
