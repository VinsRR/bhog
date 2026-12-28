"""The incremental scorer agrees with the reference, move by move."""

import numpy as np
import pytest
from data import hidden_order_paths, walks_on_graph
from reference import make_reference

from bhog import (
    IncrementalHOGScorer,
    MH_hog_detection,
    MH_hog_detection_incremental,
    NetworkConstraint,
    NoConstraint,
    canonical_nodes,
)

TOLERANCE = 1e-8


@pytest.fixture(params=["any transition", "transitions on a graph"])
def case(request):
    if request.param == "any transition":
        paths = hidden_order_paths(n_paths=40)
        return paths, NoConstraint(paths._nodes)
    paths, edges = walks_on_graph()
    return paths, NetworkConstraint(paths._nodes, edges)


def assert_same_scores(scorer, reference):
    expected = reference(scorer.g)
    np.testing.assert_allclose(scorer.per_order_loglh(), expected, rtol=0, atol=TOLERANCE)
    order, loglh = scorer.score()
    assert loglh == pytest.approx(max(expected), abs=TOLERANCE)
    assert expected[order] == pytest.approx(max(expected), abs=TOLERANCE)


@pytest.mark.parametrize("many_groups", [False, True], ids=["few groups", "many groups"])
@pytest.mark.parametrize("alphas", [(1.0, 1.0), (0.3, 3.0)], ids=str)
@pytest.mark.parametrize("max_order", [0, 1, 2, 3])
def test_every_move_and_undo(case, max_order, alphas, many_groups):
    paths, constraint = case
    nodes = canonical_nodes(paths._nodes)
    # as many groups as nodes: groups empty and fill up again all the time
    max_n_groups = len(nodes) if many_groups else 4
    rng = np.random.RandomState(max_order)
    start = {node: rng.randint(max_n_groups) for node in nodes}
    reference = make_reference(paths, nodes, max_order, constraint, *alphas)
    scorer = IncrementalHOGScorer(paths, nodes, max_order, start, *alphas, constraint=constraint)
    assert_same_scores(scorer, reference)

    for _ in range(80):
        node = nodes[rng.randint(len(nodes))]
        target = rng.randint(max_n_groups)
        if target == scorer.g[node]:
            continue
        before = dict(scorer.g)
        assert scorer.move_and_score(node, target) == scorer.score()
        assert_same_scores(scorer, reference)
        if rng.rand() < 0.5:
            scorer.undo()
            assert scorer.g == before
            assert_same_scores(scorer, reference)


def test_same_chain_as_the_reference_search(case):
    paths, constraint = case
    settings = dict(constraint=constraint, max_order=2, max_n_groups=5, n_iter=300)
    np.random.seed(7)
    order_ref, groups_ref, trace_ref = MH_hog_detection(paths, **settings)
    np.random.seed(7)
    order, groups, trace = MH_hog_detection_incremental(paths, **settings, progress=False)
    np.testing.assert_allclose(trace, trace_ref, rtol=0, atol=TOLERANCE)
    assert groups == groups_ref
    assert order == order_ref


def test_search_with_a_single_group():
    paths = hidden_order_paths(n_paths=5)
    for search in (MH_hog_detection, MH_hog_detection_incremental):
        _, groups, trace = search(paths, None, 1, 1, n_iter=10)
        assert set(groups.values()) == {0} and len(trace) == 1


def test_starting_partition_has_to_fit():
    paths = hidden_order_paths(n_paths=5)
    start = {node: 0 for node in paths.nodes}
    with pytest.raises(ValueError, match=r"from 0 to 2, not \[3\]"):
        MH_hog_detection_incremental(paths, None, 1, 3, start_node_to_group={**start, "x0": 3})
    with pytest.raises(KeyError):
        MH_hog_detection_incremental(paths, None, 1, 3, start_node_to_group={"x0": 0})


def test_snapshots_of_the_chain():
    paths = hidden_order_paths(n_paths=20)
    *_, loglh, snapshots = MH_hog_detection_incremental(
        paths, None, 2, 3, n_iter=40, trace_every=10, progress=False
    )
    assert [s["iter"] for s in snapshots] == [0, 10, 20, 30, 40]
    assert [s["loglh"] for s in snapshots] == loglh[::10]
    nodes = canonical_nodes(paths._nodes)
    last = IncrementalHOGScorer(paths, nodes, 2, snapshots[-1]["partition"])
    assert last.score()[1] == pytest.approx(loglh[-1], abs=TOLERANCE)
