"""Merging and splitting groups: correct bookkeeping, and planted groups found."""

import numpy as np
import pytest
from data import GROUPS, hidden_order_paths, same_partition, walks_on_graph
from reference import make_reference

from bhog import (
    IncrementalHOGScorer,
    MH_hog_detection_incremental,
    NetworkConstraint,
    NoConstraint,
    canonical_nodes,
    exhaustive_hog_detection,
    merge_split_hog_detection,
    order_by_bayes_factor,
)
from bhog.inference import _merge, _split

TOLERANCE = 1e-8


@pytest.fixture(params=["any transition", "transitions on a graph"])
def case(request):
    if request.param == "any transition":
        paths = hidden_order_paths(n_paths=40)
        return paths, NoConstraint(paths._nodes)
    paths, edges = walks_on_graph()
    return paths, NetworkConstraint(paths._nodes, edges)


@pytest.mark.parametrize("max_order", [1, 2, 3])
def test_scores_of_all_groups_for_a_node(case, max_order):
    paths, constraint = case
    nodes = canonical_nodes(paths._nodes)
    reference = make_reference(paths, nodes, max_order, constraint)
    rng = np.random.RandomState(max_order)
    for _ in range(5):
        groups = {node: rng.randint(6) for node in nodes}
        scorer = IncrementalHOGScorer(paths, nodes, max_order, groups, constraint=constraint)
        for node in nodes[::4]:
            loglh = scorer.conditional_scores(node, [4, 1, 0, 5])
            expected = [max(reference({**groups, node: group})) for group in [4, 1, 0, 5]]
            np.testing.assert_allclose(loglh, expected, rtol=0, atol=TOLERANCE)
        assert scorer.g == groups
        assert scorer.score()[1] == pytest.approx(max(reference(groups)), abs=TOLERANCE)


@pytest.mark.parametrize("max_order", [1, 2, 3])
def test_merging_and_splitting_groups(case, max_order):
    paths, constraint = case
    nodes = canonical_nodes(paths._nodes)
    reference = make_reference(paths, nodes, max_order, constraint)
    n_merges = n_splits = 0
    for trial in range(5):
        rng = np.random.RandomState(trial)
        groups = {node: rng.randint(5) for node in nodes}
        scorer = IncrementalHOGScorer(paths, nodes, max_order, groups, constraint=constraint)
        for _ in range(8):
            before, loglh_before = dict(scorer.g), scorer.score()[1]
            in_use = scorer.groups_in_use()
            assert set(in_use) == set(scorer.g.values())
            free = sorted(set(range(6)) - set(in_use))
            splittable = [group for group in in_use if scorer.size[group] > 1]
            if free and splittable and rng.rand() < 0.5:
                group = splittable[rng.randint(len(splittable))]
                moves = _split(scorer, group, free[0], 2, 1, rng)
                n_splits += 1
            elif len(in_use) > 1:
                source, target = rng.choice(in_use, 2, replace=False).tolist()
                moves = _merge(scorer, source, target)
                assert source not in scorer.groups_in_use()
                n_merges += 1
            else:
                continue
            assert scorer.score()[1] == pytest.approx(max(reference(scorer.g)), abs=TOLERANCE)
            if rng.rand() < 0.5:
                scorer.undo(moves)
                assert scorer.g == before
                assert scorer.score()[1] == pytest.approx(loglh_before, abs=TOLERANCE)
    assert n_merges > 8 and n_splits > 8


def best_of(search, **settings):
    runs = []
    for seed in range(3):
        np.random.seed(seed)
        runs.append(search(**settings))
    return max(runs, key=lambda run: max(run[2]))


@pytest.mark.parametrize("search, settings", [
    (merge_split_hog_detection, {"n_rounds": 4}),
    (MH_hog_detection_incremental, {"n_iter": 3000}),
], ids=["merge-split", "single nodes"])
def test_finds_groups_hidden_from_first_order_models(search, settings):
    paths = hidden_order_paths()
    order, groups, trace = best_of(search, paths=paths, constraint=None, max_order=3,
                                   max_n_groups=6, **settings)
    assert order == 2
    assert same_partition(groups, GROUPS)
    scorer = IncrementalHOGScorer(paths, canonical_nodes(paths._nodes), 3, groups)
    assert max(trace) == pytest.approx(scorer.score()[1], abs=TOLERANCE)
    assert order_by_bayes_factor(scorer.per_order_loglh()) == 2


def test_search_reaches_the_best_partition_of_a_small_graph():
    # 6 nodes in 3 groups: few enough to score every partition
    paths = hidden_order_paths(n_paths=60)
    small = type(paths)()
    for length in paths.lengths():
        for path in paths.paths_of_length(length):
            small.add_path(tuple(f"{node[0]}{int(node[1]) % 2}" for node in path),
                           paths.path_counter(path))
    order, grouping, loglh = exhaustive_hog_detection(small, None, 2, 4)
    found = best_of(merge_split_hog_detection, paths=small, constraint=None, max_order=2,
                    max_n_groups=4, n_rounds=4)
    assert (found[0], max(found[2])) == (order, pytest.approx(loglh, abs=TOLERANCE))
    assert same_partition(found[1], dict(zip(canonical_nodes(small._nodes), grouping)))


def test_bayes_factor_rule():
    log_150 = np.log(150)
    assert order_by_bayes_factor([-10.0]) == 0
    assert order_by_bayes_factor([-10.0, -10.0 + 0.9 * log_150]) == 0
    assert order_by_bayes_factor([-10.0, -10.0 + 1.1 * log_150]) == 1
    # order 2 beats order 0 clearly, but not order 1
    assert order_by_bayes_factor([-100.0, -50.0, -50.0 + 0.5 * log_150]) == 1
    assert order_by_bayes_factor([-100.0, -50.0, -50.0 + 0.5 * log_150], eps=1) == 2
