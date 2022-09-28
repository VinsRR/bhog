import numpy as np
from paths import Paths
from constraint import Constraint
from BMON import BayesMultiOrderNetworkModel
from math import isclose


from constraint import Constraint, NetworkConstraint
from transition_counts import *
from itertools import combinations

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



def compare_dicts_of_dicts(f_d,d):
     res = True
     for i in f_d:
         for j in f_d[i]:
            for k in f_d[i][j]:
                case = f_d[i][j][k]==d[i][j][k]
                res = res and case
                if not case:
                    print("first index {}, second index {}".format(i,j))
                    print("function calculated ", f_d[i][j])
                    print("output should be ", d[i][j])
     for i in d:
         for j in d[i]:
            for k in d[i][j]:
                case = f_d[i][j][k]==d[i][j][k]
                res = res and case
                if not case:
                    print("first index {}, second index {}".format(i,j))
                    print("function calculated ", f_d[i][j])
                    print("output should be ", d[i][j])
     return res



def test_TransitionsEMS_relabeling_network_constraint():
    gt_relabeled_dict = {0:  {(): {'P': 3, 'Q': 3}},
            1: {('P',): {'P': 2, 'Q': 1}, ('Q',): {'Q': 2}},
            2: {('P', 'P'): {'P': 1, 'Q': 1},
                ('P', 'Q'): {'Q': 1},
                ('Q', 'Q'): {'Q': 1}}}
    constraint = NetworkConstraint(nodes = set(list("ABCDEF")), edges=list(combinations(list("ABCDEF"),2)))
    T = TransitionsEMS(2, constraint_for_safety=constraint)
    p = tuple(list("ABCDEF"))
    T.add_path(p)
    node_to_label = {"A":"P","B":"P","C":"P", "D":"Q", "E":"Q" , "F":"Q"}
    T_relabled = T.relabel_nodes(node_to_label)
    assert compare_dicts_of_dicts(T_relabled._stationary_transitions,gt_relabeled_dict), "Wrong transition counts after relabeling"


def test_TransitionsEMS_relabeling_constraint():
    gt_relabeled_dict = {0:  {(): {'P': 3, 'Q': 3}},
            1: {('P',): {'P': 2, 'Q': 1}, ('Q',): {'Q': 2}},
            2: {('P', 'P'): {'P': 1, 'Q': 1},
                ('P', 'Q'): {'Q': 1},
                ('Q', 'Q'): {'Q': 1}}}
    constraint = Constraint(nodes = set(list("ABCDEF")))
    T = TransitionsEMS(2, constraint_for_safety=constraint)
    p = tuple(list("ABCDEF"))
    T.add_path(p)
    node_to_label = {"A":"P","B":"P","C":"P", "D":"Q", "E":"Q" , "F":"Q"}
    T_relabled = T.relabel_nodes(node_to_label)
    assert compare_dicts_of_dicts(T_relabled._stationary_transitions,gt_relabeled_dict), "Wrong transition counts after relabeling"


def test_TransitionsEMS_relabeling_no_constraint():
    gt_relabeled_dict = {0:  {(): {'P': 3, 'Q': 3}},
            1: {('P',): {'P': 2, 'Q': 1}, ('Q',): {'Q': 2}},
            2: {('P', 'P'): {'P': 1, 'Q': 1},
                ('P', 'Q'): {'Q': 1},
                ('Q', 'Q'): {'Q': 1}}}
    T = TransitionsEMS(2) 
    p = tuple(list("ABCDEF"))
    T.add_path(p)
    node_to_label = {"A":"P","B":"P","C":"P", "D":"Q", "E":"Q" , "F":"Q"}
    T_relabled = T.relabel_nodes(node_to_label)
    assert compare_dicts_of_dicts(T_relabled._stationary_transitions,gt_relabeled_dict), "Wrong transition counts after relabeling"