import numpy as np
import pytest
from scipy.special import loggamma
import scipy.sparse as _sparse

from math import isclose


from itertools import combinations, permutations, product
from collections import Counter

from bhog.paths import Paths
from bhog.constraint import Constraint, NetworkConstraint
from bhog.bmon import BayesMultiOrderNetwork, MultiOrderNetwork, opt_order_bayes_factors
from bhog.hogdynamics import BHOG, HOG, BayesianEmissionModel, EmissionModel
from bhog.transition_counts import Transitions, TransitionsEMS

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
    for i in f_d:
        for j in f_d[i]:
            assert isclose(
                f_d[i][j],
                d[i][j],
                rel_tol=1e-9, abs_tol=0.0), f"first index {i}, second index {j}, function calculated {f_d[i][j]}, output should be {d[i][j]}"
    for i in d:
        for j in d[i]:
            assert isclose(
                f_d[i][j],
                d[i][j],
                rel_tol=1e-9, abs_tol=0.0), f"first index {i}, second index {j}, function calculated {f_d[i][j]}, output should be {d[i][j]}"
    return True

def compare_dicts_of_dicts_of_dicts(f_d,d):
    for i in f_d:
        for j in f_d[i]:
            for k in f_d[i][j]:
                assert isclose(
                    f_d[i][j][k],
                    d[i][j][k],
                    rel_tol=1e-9, abs_tol=0.0), f"first index {i}, second index {j}, third index {k}, function calculated {f_d[i][j][k]}, output should be  {d[i][j][k]}"
        
    for i in d:
        for j in d[i]:
            for k in d[i][j]:
                assert isclose(
                    f_d[i][j][k],
                    d[i][j][k],
                    rel_tol=1e-9, abs_tol=0.0), f"first index {i}, second index {j}, third index {k}, function calculated {f_d[i][j][k]}, output should be  {d[i][j][k]}"
    return True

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
    assert compare_dicts_of_dicts_of_dicts(T_relabled._stationary_transitions,gt_relabeled_dict), "Wrong transition counts after relabeling"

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
    assert compare_dicts_of_dicts_of_dicts(T_relabled._stationary_transitions,gt_relabeled_dict), "Wrong transition counts after relabeling"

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
    assert compare_dicts_of_dicts_of_dicts(T_relabled._stationary_transitions,gt_relabeled_dict), "Wrong transition counts after relabeling"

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
    assert compare_dicts_of_dicts_of_dicts(T_relabled._transitions,gt_relabeled_dict), "Wrong transition counts after relabeling"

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
    hog = BHOG(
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
    hog = BHOG(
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
    hog = BHOG(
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
    hog = BHOG(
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

def test_bmon_adjacency_matrices():
    nodes = set("123")
    edges = permutations(nodes,2)
    constraint = NetworkConstraint(
        nodes = nodes, 
        edges = edges)

    bmon = BayesMultiOrderNetwork(max_order =2, constraint=constraint)
    A, hon_node_to_index, node_to_index = bmon.adjacency_matrix_BaCon(2)
    for combi3 in product(nodes,repeat=3):
        start = combi3[:2]
        end = combi3[2]
        if start[0] == start[1]:
            assert start not in hon_node_to_index, "this history should not be in the matrix, because it is impossible by the constraint."
        else:
            assert A[hon_node_to_index[start],node_to_index[end]] == 1*(end != start[1]), f"starting HON node {start}, ending node{end}."
    
    A, hon_node_to_index, node_to_index = bmon.adjacency_matrix_observations(2)
    for combi3 in product(nodes,repeat=3):
        start = combi3[:2]
        end = combi3[2]
        if start[0] == start[1]:
            assert start not in hon_node_to_index, "this history should not be in the matrix, because it is impossible by the constraint."
        else:
            assert A[hon_node_to_index[start],node_to_index[end]] == 0, "all should be zero."
    
    
    A, hon_node_to_index, node_to_index = bmon.adjacency_matrix_BaCon(1)
    for combi2 in product(nodes,repeat=2):
        start = combi2[:1]
        end = combi2[1]
        assert A[hon_node_to_index[start],node_to_index[end]] == 1*(end != start[0]), f"starting HON node {start}, ending node{end}."
    

    A, hon_node_to_index, node_to_index = bmon.adjacency_matrix_observations(1)
    for combi2 in product(nodes,repeat=2):
        start = combi2[:1]
        end = combi2[1]
        assert A[hon_node_to_index[start],node_to_index[end]] == 0, "all should be one in order zero."
    
    
    A, hon_node_to_index, node_to_index = bmon.adjacency_matrix_observations(0)    
    assert np.all(A.data == np.zeros(len(nodes))), "all should be zero in order zero."
    A, hon_node_to_index, node_to_index = bmon.adjacency_matrix_BaCon(0)
    assert np.all(A.data == np.ones(len(nodes))), "all should be one in order zero."

    paths = Paths()
    paths.add_path(tuple("123"))
    bmon.observe_paths(paths)

    A, hon_node_to_index, node_to_index = bmon.adjacency_matrix_BaCon(2)
    for combi3 in product(nodes,repeat=3):
        start = combi3[:2]
        end = combi3[2]
        if start[0] == start[1]:
            assert start not in hon_node_to_index, "this history should not be in the matrix, because it is impossible by the constraint."
        elif start == ("1","2") and end =="3":
            assert A[hon_node_to_index[start],node_to_index[end]] == 2
        else:
            assert A[hon_node_to_index[start],node_to_index[end]] == 1*(end != start[1]), f"starting HON node {start}, ending node{end}."
    
    A, hon_node_to_index, node_to_index = bmon.adjacency_matrix_observations(2)
    for combi3 in product(nodes,repeat=3):
        start = combi3[:2]
        end = combi3[2]
        if start[0] == start[1]:
            assert start not in hon_node_to_index, "this history should not be in the matrix, because it is impossible by the constraint."
        elif start == ("1","2") and end =="3":
            assert A[hon_node_to_index[start],node_to_index[end]] == 1
        else:
            assert A[hon_node_to_index[start],node_to_index[end]] == 0, "all should be zero."
    
    
    A, hon_node_to_index, node_to_index = bmon.adjacency_matrix_BaCon(1)
    for combi2 in product(nodes,repeat=2):
        start = combi2[:1]
        end = combi2[1]
        if start == ("1",) and end =="2":
            assert A[hon_node_to_index[start],node_to_index[end]] == 2
        else:
            assert A[hon_node_to_index[start],node_to_index[end]] == 1*(end != start[0]), f"starting HON node {start}, ending node{end}."
    

    A, hon_node_to_index, node_to_index = bmon.adjacency_matrix_observations(1)
    for combi2 in product(nodes,repeat=2):
        start = combi2[:1]
        end = combi2[1]
        if start == ("1",) and end =="2":
            assert A[hon_node_to_index[start],node_to_index[end]] == 1
        else:
            assert A[hon_node_to_index[start],node_to_index[end]] == 0, "all these should be one in order zero."
    
    
    A, hon_node_to_index, node_to_index = bmon.adjacency_matrix_observations(0)
    assert A[hon_node_to_index[tuple()],node_to_index["1"]] == 1, "the one we observed."
    assert np.all(A[:,[i for n,i in node_to_index.items() if n!="1"]] == np.zeros(len(nodes)-1)), "all should be zero in order zero."
    A, hon_node_to_index, node_to_index = bmon.adjacency_matrix_BaCon(0)
    assert A[hon_node_to_index[tuple()],node_to_index["1"]] == 2, "the one we observed."
    assert  np.all(A[:,[i for n,i in node_to_index.items() if n!="1"]] == np.ones(len(nodes)-1)), "all should be one in order zero."

def test_MON_import_Tmat():
    nodes = list("123")
    mon = MultiOrderNetwork(2,nodes = nodes)
    Tmat = _sparse.csr_matrix(
        [[0.08436187, 0.        , 0.91563813],
         [0.71299827, 0.28700173, 0.        ],
         [0.        , 0.53470288, 0.46529712],
         [0.95541535, 0.04458465, 0.        ],
         [0.        , 0.83058275, 0.16941725],
         [0.1913661 , 0.        , 0.8086339 ]]
    )
    h2i = {('1', '3'): 0, ('1', '2'): 1, ('3', '1'): 2, ('3', '2'): 3, ('2', '1'): 4, ('2', '3'): 5}
    n2i = {'1': 0, '3': 1, '2': 2}
    mon.import_Tmat(2,Tmat,h2i,n2i)
    print(nodes)
    res = [[0.08436187, 0.91563813, 0.        ],
           [0.71299827, 0.        , 0.28700173],
           [0.        , 0.46529712, 0.53470288],
           [0.95541535, 0.        , 0.04458465],
           [0.        , 0.16941725, 0.83058275],
           [0.1913661 , 0.8086339 , 0.        ]]
    assert np.all(mon.Tmats[2].todense() == res), "something about importing a transition matrix."

def test_MON_from_BMON():
    nodes = set("123")
    edges = permutations(nodes,2)
    constraint = NetworkConstraint(
        nodes = nodes, 
        edges = edges)

    bmon = BayesMultiOrderNetwork(max_order =2, constraint=constraint)
    
    paths = Paths()
    paths.add_path(tuple("123"))
    bmon.observe_paths(paths)

    mon = bmon.sample_MON()
    mon = bmon.generate_MON_BaCon()
    for i in "123":
        if i == "1":
            assert isclose(
                mon.Tmats[0][mon.hon_node_to_id[0][tuple()],mon.node_to_id[i]], 
                0.5,
                rel_tol=1e-9, abs_tol=0.0), "Wrong probability."
        else:
            assert isclose(
                mon.Tmats[0][mon.hon_node_to_id[0][tuple()],mon.node_to_id[i]],
                0.25,
                rel_tol=1e-9, abs_tol=0.0), "Wrong probability."

    for i in "123":
        for j in "123":
            if i == "1":
                if j == "2":
                    assert isclose(
                        mon.Tmats[1][mon.hon_node_to_id[1][(i,)],mon.node_to_id[j]], 
                        2/3, 
                        rel_tol=1e-9, abs_tol=0.0), "Wrong probability."
                elif j== "3":
                    assert isclose(
                        mon.Tmats[1][mon.hon_node_to_id[1][(i,)],mon.node_to_id[j]], 
                        1/3, 
                        rel_tol=1e-9, abs_tol=0.0), "Wrong probability."
                else:
                    assert isclose(
                        mon.Tmats[1][mon.hon_node_to_id[1][(i,)],mon.node_to_id[j]],
                        0, 
                        rel_tol=1e-9, abs_tol=0.0), "Wrong probability."
            elif i==j:
                assert isclose(
                    mon.Tmats[1][mon.hon_node_to_id[1][(i,)],mon.node_to_id[j]],
                    0,
                    rel_tol=1e-9, abs_tol=0.0), "Wrong probability."
            else:
                
                assert isclose(
                    mon.Tmats[1][mon.hon_node_to_id[1][(i,)],mon.node_to_id[j]],
                    0.5,
                    rel_tol=1e-9, abs_tol=0.0), "Wrong probability."
    for i in permutations("123",2):
        for j in "123":
            if i == ("1","2"):
                if j == "3":
                    assert isclose(
                        mon.Tmats[2][mon.hon_node_to_id[2][i],mon.node_to_id[j]], 
                        2/3, 
                        rel_tol=1e-9, abs_tol=0.0), "Wrong probability."
                elif j== "1":
                    assert isclose(
                        mon.Tmats[2][mon.hon_node_to_id[2][i],mon.node_to_id[j]], 
                        1/3, 
                        rel_tol=1e-9, abs_tol=0.0), "Wrong probability."
                else:
                    assert isclose(
                        mon.Tmats[2][mon.hon_node_to_id[2][i],mon.node_to_id[j]], 
                        0, 
                        rel_tol=1e-9, abs_tol=0.0), "Wrong probability."
            elif i[1]==j:
                assert isclose(
                    mon.Tmats[2][mon.hon_node_to_id[2][i],mon.node_to_id[j]], 
                    0, 
                    rel_tol=1e-9, abs_tol=0.0), "Wrong probability."
            else:
                assert isclose(
                    mon.Tmats[2][mon.hon_node_to_id[2][i],mon.node_to_id[j]], 
                    0.5, 
                    rel_tol=1e-9, abs_tol=0.0), "Wrong probability."

def test_EmissionModel():
    em = EmissionModel(dict(zip("abc", "007")))
    assert em.nodes == ["a", "b", "c"] and em.groups == ["0", "0", "7"]

def test_EmissionModel_from_BEM():
    bem = BayesianEmissionModel( dict(zip("abc", "007")))
    
    bem.observe_path(tuple("ac"))
    bem.generate_emission_model_sample()
    em = bem.generate_emission_model_expectation()
    res = {'0': {'a': 0.6666666666666666, 'b': 0.3333333333333333}, '7': {'c': 1.0}}
    assert compare_dicts_of_dicts(em.group_to_node_to_probabilities,res)
    

def test_unknown_group():
    bem = BayesianEmissionModel(dict(zip("abc", "007")))
    with pytest.raises(KeyError):
        bem.emit_node_from_group("5")
    assert np.isfinite(bem.loglh_emissions(Counter("aab")))

def test_HOG_needs_a_multi_order_network():
    with pytest.raises(AssertionError, match="^multi_order_network should be"):
        HOG(EmissionModel({"a": 0}), None)

def test_opt_order_bayes_factors():
    np.random.seed(1)
    paths_np = np.random.randint(0,10,(100,50))
    paths = Paths()
    for path in paths_np:
        paths.add_path(tuple(path))
    constraint = NetworkConstraint(nodes = list(range(10)), edges=list(set(permutations(
        list(range(10)) + list(range(10)),
        2))))

    opt_order, _ = opt_order_bayes_factors(paths, max_order=3, constraint=constraint)
    assert opt_order == 0, "Wrong optimal order"

    bmon = BayesMultiOrderNetwork(2,constraint=constraint)
    mon = bmon.sample_MON()
    length = 10
    n_paths = 500
    paths = Paths()
    for _ in range(n_paths):
        paths.add_path(mon.generate_path(length))

    opt_order, _ = opt_order_bayes_factors(paths, max_order=3, constraint=constraint)
    assert opt_order == 2, "Wrong optimal order"


def test_generate_hog_paths():
    node_to_group = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2}
    group_constraint = NetworkConstraint(
        nodes=set(node_to_group.values()),
        edges=list(permutations(set(node_to_group.values()),2))
        )

    bhog = BHOG(
        group_K = 2,
        group_constraint = group_constraint,
        node_to_group=node_to_group,
        group_alpha_0 = 1,
        emissions_alpha_0 = 1
        )

    hog = bhog.sample_hog()
    paths = hog.generate_paths(2,3)
    assert paths.total_number() == 2 and paths.lengths() == [2]
