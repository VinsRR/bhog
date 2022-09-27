import numpy as np
from paths import Paths
from constraint import Constraint
from bayes_multi_order_model_1 import BayesMultiOrderNetworkModel
from math import isclose

def test_BMON():
    seed_result = {
            1:-9740.506674789118,
            2:-9772.639049314283
            }
    for random_seed in seed_result.keys():
        np.random.seed(random_seed)
        paths_np = np.random.randint(0,10,(100,50))
        paths = Paths()
        for path in paths_np:
            paths.add_path(tuple(path))
        constraint = Constraint(nodes=set(range(10)))
        BMON = BayesMultiOrderNetworkModel(3,constraint)
        BMON.observe_paths(paths)
        loglh = BMON.loglh_paths(paths)
        assert isclose(loglh,seed_result[random_seed], rel_tol=1e-9, abs_tol=0.0), "Wrong log-likelihood"