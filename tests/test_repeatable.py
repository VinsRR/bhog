"""The same seed gives the same result."""

import numpy as np
import pytest
from data import hidden_order_paths

from bhog import (
    MH_hog_detection,
    MH_hog_detection_incremental,
    gibbs_hog_detection,
    merge_split_hog_detection,
)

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
