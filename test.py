import numpy as np
from scipy.special import loggamma

from math import isclose


from itertools import combinations, permutations
from collections import Counter

from paths import Paths
from constraint import Constraint, NetworkConstraint
from bmon import BayesMultiOrderNetwork
from hogdynamics import HOG, BayesianEmissionModel
from transition_counts import *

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
        BMON = BayesMultiOrderNetwork(3,constraint)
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

def test_Transitions_relabeling():
    gt_relabeled_dict = {0:  {(): {'P': 1}},
            1: {('P',): {'P': 1}},
            2: {('P', 'P'): {'P': 1, 'Q': 1},
                ('P', 'Q'): {'Q': 1},
                ('Q', 'Q'): {'Q': 1}}}
    # constraint = NetworkConstraint(nodes = set(list("ABCDEF")), edges=list(combinations(list("ABCDEF"),2)))
    T = Transitions(2) #, constraint_for_safety=constraint)
    p = tuple(list("ABCDEF"))
    T.add_path(p)
    node_to_label = {"A":"P","B":"P","C":"P", "D":"Q", "E":"Q" , "F":"Q"}
    T_relabled = T.relabel_nodes(node_to_label)
    assert compare_dicts_of_dicts(T_relabled._transitions,gt_relabeled_dict), "Wrong transition counts after relabeling"

def lnbeta_multivariate(x):
    return np.sum(loggamma(x)) - loggamma(np.sum(x))

def test_BEM_loglh():
    BEM = BayesianEmissionModel(dict(zip("abcdef","000111")))
    assert BEM.loglh_emissions(Counter("aab")) == lnbeta_multivariate(np.array([1,2,3])) - lnbeta_multivariate(np.array([1,1,1])), "error in BEM loglh calculation"
    assert BEM.loglh_emissions(Counter("aabd")) == lnbeta_multivariate(np.array([1,2,3])) + lnbeta_multivariate(np.array([1,1,2])) - 2*lnbeta_multivariate(np.array([1,1,1])), "error in BEM loglh calculation"

    BEM.observe_emissions(Counter("a"))
    assert BEM.loglh_emissions(Counter("aab")) == lnbeta_multivariate(np.array([1,2,4])) - lnbeta_multivariate(np.array([1,1,2])), "error in BEM loglh calculation"
    assert BEM.loglh_emissions(Counter("aabd")) == lnbeta_multivariate(np.array([1,2,4])) - lnbeta_multivariate(np.array([1,1,1])), "error in BEM loglh calculation"

    BEM.observe_emissions(Counter("ee"))
    assert BEM.loglh_emissions(Counter("aab")) == lnbeta_multivariate(np.array([1,2,4])) - lnbeta_multivariate(np.array([1,1,2])), "error in BEM loglh calculation"
    assert BEM.loglh_emissions(Counter("aabd")) == lnbeta_multivariate(np.array([1,2,4])) - lnbeta_multivariate(np.array([1,1,2])) + lnbeta_multivariate(np.array([1,2,3])) - lnbeta_multivariate(np.array([1,1,3])), "error in BEM loglh calculation"

def test_BEM_observe_path():
    BEM = BayesianEmissionModel(dict(zip("abdef","00111")))
    BEM.observe_path(tuple(list("abde")),3)
    assert isclose(BEM.loglh_emissions(Counter("aab")) , lnbeta_multivariate(np.array([6,5])) - lnbeta_multivariate(np.array([4,4])),rel_tol=1e-9, abs_tol=0.0), "error in BEM loglh calculation from paths"
    assert isclose(BEM.loglh_emissions(Counter("aabe")) , lnbeta_multivariate(np.array([6,5])) - lnbeta_multivariate(np.array([4,4])) +lnbeta_multivariate(np.array([4,5,1])) - lnbeta_multivariate(np.array([4,4,1])) ,rel_tol=1e-9, abs_tol=0.0), "error in BEM loglh calculation from paths"

def test_BEM_observe_paths():
    BEM = BayesianEmissionModel(dict(zip("abdef","00111")))
    paths = Paths()
    paths.add_path(tuple(list("abde")),3)
    BEM.observe_paths(paths)
    assert isclose(BEM.loglh_emissions(Counter("aab")) , lnbeta_multivariate(np.array([6,5])) - lnbeta_multivariate(np.array([4,4])),rel_tol=1e-9, abs_tol=0.0), "error in BEM loglh calculation from paths"
    assert isclose(BEM.loglh_emissions(Counter("aabe")) , lnbeta_multivariate(np.array([6,5])) - lnbeta_multivariate(np.array([4,4])) +lnbeta_multivariate(np.array([4,5,1])) - lnbeta_multivariate(np.array([4,4,1])) ,rel_tol=1e-9, abs_tol=0.0), "error in BEM loglh calculation from paths"

def test_HOG_1():
    constraint = NetworkConstraint(
        nodes = set("12"), 
        edges = [("1","2"), ("2","1")] )
    hog = HOG(
        2,
        group_constraint=constraint, 
        node_to_group=dict(zip("abcd", "1122")))
    computed_by_hog = hog.loglh_path(tuple("acbd"))
    manually_computed = (
            -2*lnbeta_multivariate([1,1]) 
            + 2*lnbeta_multivariate([2,2]) # concludes emmision probabilites
            
            +lnbeta_multivariate([2,1])
            -lnbeta_multivariate([1,1]) # first step ()->"1"
            
        )
    assert isclose(manually_computed,computed_by_hog, rel_tol=1e-9, abs_tol=0.0), "Wrong log-likelihood"

def test_HOG_2():
    constraint = NetworkConstraint(
        nodes = set("123"), 
        edges = permutations("123",2))
    hog = HOG(
        2,
        group_constraint=constraint, 
        node_to_group=dict(zip("abcdef", "112233")))
    computed_by_hog = hog.loglh_path(tuple("acbd"))
    manually_computed = (
            -2*lnbeta_multivariate([1,1]) 
            + 2*lnbeta_multivariate([2,2]) # concludes emmision probabilites
            
            +lnbeta_multivariate([2,1,1])
            -lnbeta_multivariate([1,1,1]) # first step ()->"1"
            
            +lnbeta_multivariate([2,1])
            -lnbeta_multivariate([1,1]) # second step ("1")->"2" (the other one is "3")

            +lnbeta_multivariate([2,1])
            -lnbeta_multivariate([1,1]) # third step ("1","2")->"1" (the other is "3")

            +lnbeta_multivariate([2,1])
            -lnbeta_multivariate([1,1]) # fourth step ("2","1")->"2" (the other is "3")

        )
    assert isclose(manually_computed,computed_by_hog, rel_tol=1e-9, abs_tol=0.0), "Wrong log-likelihood"

def test_HOG_3():
    constraint = NetworkConstraint(
        nodes = set("12"), 
        edges = [("1","2"), ("2","1")] )
    hog = HOG(
        2,
        group_constraint=constraint, 
        node_to_group=dict(zip("abcd", "1122")))
    paths = Paths()
    paths.add_path(tuple("acbd"), number_of_instances_of_path=2)
    computed_by_hog = hog.loglh_paths(paths)
    manually_computed = (
            - lnbeta_multivariate([1,1]) 
            + lnbeta_multivariate([3,3]) # concludes emmision probabilites
            
            - lnbeta_multivariate([1,1]) 
            + lnbeta_multivariate([3,3]) # concludes emmision probabilites
            
            +lnbeta_multivariate([3,1])
            -lnbeta_multivariate([1,1]) # first step ()->"1"
            
        )
    assert isclose(manually_computed,computed_by_hog, rel_tol=1e-9, abs_tol=0.0), "Wrong log-likelihood"

def test_HOG_4():
    constraint = NetworkConstraint(
        nodes = set("123"), 
        edges = permutations("123",2))
    hog = HOG(
        2,
        group_constraint=constraint, 
        node_to_group=dict(zip("abcdef", "112233")))
    
    paths = Paths()
    paths.add_path(tuple("acbd"), number_of_instances_of_path=2)
    paths.add_path(tuple("bcbd"))

    computed_by_hog = hog.loglh_paths(paths)
    manually_computed = (
            - lnbeta_multivariate([1,1]) 
            + lnbeta_multivariate([3,5]) # group 1 
            
            - lnbeta_multivariate([1,1]) 
            + lnbeta_multivariate([4,4]) # concludes emmision probabilites
            
            - lnbeta_multivariate([1,1,1])
            + lnbeta_multivariate([4,1,1]) # first step ()->"1"
            
            - lnbeta_multivariate([1,1]) # second step ("1")->"2" (the other one is "3")
            + lnbeta_multivariate([4,1])

            - lnbeta_multivariate([1,1]) # third step ("1","2")->"1" (the other is "3")
            + lnbeta_multivariate([4,1])

            - lnbeta_multivariate([1,1]) # fourth step ("2","1")->"2" (the other is "3")
            + lnbeta_multivariate([4,1])
        )
    
    assert isclose(manually_computed,computed_by_hog, rel_tol=1e-9, abs_tol=0.0), "Wrong log-likelihood"

