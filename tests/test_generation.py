"""Generating paths, transition counts, and the enumeration of partitions."""

from collections import Counter

import numpy as np
import pytest
from data import same_partition

from bhog import (
    BHOG,
    BayesMultiOrderNetwork,
    MH_hog_detection,
    MH_hog_detection_incremental,
    MultiOrderNetwork,
    NetworkConstraint,
    NoConstraint,
    Paths,
    Transitions,
    TransitionsEMS,
    exhaustive_hog_detection,
    fit_bhog,
)
from bhog.hogdynamics import _partitions

# nodes that numpy would change if it stored them in an array
NODES = {"tuples": [(0, 1), (1, 0), (1, 1), (2, 0)], "mixed": [1, "a", 2.5, ("b",)],
         "strings": list("abcd"), "integers": [3, 5, 8, 13]}


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("nodes", NODES.values(), ids=NODES)
def test_generated_paths_keep_the_nodes(nodes, order):
    groups = {node: i % 2 for i, node in enumerate(nodes)}
    hog = BHOG(order, NoConstraint([0, 1]), groups).sample_hog()
    paths = hog.generate_paths(20, 6)
    assert paths.total_number() == 20 and paths.lengths() == [5]
    assert {(type(node), node) for node in paths._nodes} == {(type(node), node) for node in nodes}


@pytest.mark.parametrize("nodes", NODES.values(), ids=NODES)
def test_searches_accept_any_kind_of_node(nodes):
    rng = np.random.default_rng(0)
    paths = Paths([tuple(nodes[i] for i in rng.integers(4, size=8)) for _ in range(10)])
    a = MH_hog_detection(paths, None, 1, 3, n_iter=30, seed=1)
    b = MH_hog_detection_incremental(paths, None, 1, 3, n_iter=30, seed=1)
    # partitions that differ only in the names of the groups are equally good
    assert same_partition(a[1], b[1]) and set(a[1]) == set(nodes)
    assert set(fit_bhog(paths, 1, 3)[1]) == set(nodes)


def test_order_zero_draws_independent_nodes():
    bmon = BayesMultiOrderNetwork(0, NoConstraint("ab"))
    bmon.observe_paths(Paths(["aaab"] * 1000))
    drawn = Counter(bmon.generate_random_path_of_length(2000))
    assert drawn["a"] / 2000 == pytest.approx(0.75, abs=0.05)
    paths = bmon.generate_MON_BaCon().generate_paths(200, 10)
    drawn = Counter(node for path in paths.iter_paths() for node in path * paths.path_counter(path))
    assert drawn["a"] / 2000 == pytest.approx(0.75, abs=0.05)


def test_paths_end_where_nothing_can_follow():
    bmon = BayesMultiOrderNetwork(1, NetworkConstraint("abc", [("a", "b"), ("b", "c")]))
    network = bmon.generate_MON_BaCon()
    assert isinstance(network, MultiOrderNetwork)
    ends = {("c",), ("b", "c"), ("a", "b", "c")}
    assert set(network.generate_paths(100, 5).iter_paths()) == ends
    assert {bmon.generate_random_path_of_length(5) for _ in range(100)} == ends


def test_adding_transition_counts():
    one, two, both = TransitionsEMS(2), TransitionsEMS(2), TransitionsEMS(2)
    one.add_path((1, 2, 3))
    two.add_path((1, 2, 1, 2))
    both.add_paths(Paths([(1, 2, 3), (1, 2, 1, 2)]))
    total = one + two
    assert total._start_transitions == both._start_transitions
    assert total._stationary_transitions == both._stationary_transitions


def test_asking_for_a_count_does_not_add_a_history():
    counts = Transitions(2)
    counts.add_path((1, 2, 3))
    assert counts.get_transition_counter((3, 3), 1) == counts.get_history_counter((3,)) == 0
    assert counts.get_transitions_given_hist((2, 1)) == Counter()
    assert counts.get_histories() == [(), (1,), (1, 2)]


def test_changing_exported_counts_leaves_the_original_alone():
    counts, same = TransitionsEMS(2), TransitionsEMS(2)
    counts.add_path((1, 2, 3))
    same.add_path((1, 2, 3))
    counts.export_transitions(1).add_path((1, 2))
    assert counts._start_transitions == same._start_transitions
    assert counts._stationary_transitions == same._stationary_transitions


def test_enumeration_visits_every_partition_once():
    # Stirling numbers: partitions of 6 nodes into 1, 2, 3 and 4 groups
    sizes = Counter(len(set(partition)) for partition in _partitions(6, 4))
    assert sizes == {1: 1, 2: 31, 3: 90, 4: 65}
    assert len({frozenset(frozenset(i for i in range(6) if p[i] == g) for g in p)
                for p in _partitions(6, 4)}) == 187


def test_enumeration_includes_the_last_partition():
    # a | b | c d e, the partition that comes last when they are listed in order
    rng = np.random.default_rng(0)
    paths = Paths([tuple(x for _ in range(4) for x in ("a", "b", "cde"[rng.integers(3)]))
                   for _ in range(30)])
    order, grouping, _ = exhaustive_hog_detection(paths, None, 1, 3)
    assert (order, grouping) == (1, (0, 1, 2, 2, 2))
    assert same_partition(fit_bhog(paths, 1, 3)[1], dict(zip("abcde", grouping)))
