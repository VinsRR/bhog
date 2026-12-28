"""Gibbs sampling and merge-split moves: correct bookkeeping, and planted groups found."""

import numpy as np
import pytest
from data import GROUPS, hidden_order_paths, same_partition, walks_on_graph
from reference import make_reference

from bhog import (
    IncrementalHOGScorer,
    NetworkConstraint,
    NoConstraint,
    canonical_nodes,
    exhaustive_hog_detection,
    gibbs_hog_detection,
    merge_split_hog_detection,
    order_by_bayes_factor,
)
from bhog.inference import _free_group_label, _merge_into, _occupied_groups, _restricted_split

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
            loglh, _ = scorer.conditional_scores(node, 6)
            expected = [max(reference({**groups, node: group})) for group in range(6)]
            np.testing.assert_allclose(loglh, expected, rtol=0, atol=TOLERANCE)
            subset = scorer.conditional_scores_subset(node, [4, 1])
            np.testing.assert_allclose([s[1] for s in subset], [expected[4], expected[1]],
                                       rtol=0, atol=TOLERANCE)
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
            occupied = _occupied_groups(scorer)
            free = _free_group_label(scorer, 6)
            splittable = [group for group in occupied if scorer.group_size[group] > 1]
            if free is not None and splittable and rng.rand() < 0.5:
                group = splittable[rng.randint(len(splittable))]
                log, _, loglh = _restricted_split(scorer, group, free, 2, 1.0, rng)
                n_splits += 1
            elif len(occupied) > 1:
                source, target = rng.choice(occupied, 2, replace=False)
                log, _, loglh = _merge_into(scorer, source, target)
                assert source not in _occupied_groups(scorer)
                n_merges += 1
            else:
                continue
            assert loglh == pytest.approx(max(reference(scorer.g)), abs=TOLERANCE)
            if rng.rand() < 0.5:
                scorer.revert_moves(log)
                assert scorer.g == before
                assert scorer.score()[1] == pytest.approx(loglh_before, abs=TOLERANCE)
    assert n_merges > 8 and n_splits > 8


def test_moves_given_as_a_list(case):
    paths, constraint = case
    nodes = canonical_nodes(paths._nodes)
    groups = {node: i % 3 for i, node in enumerate(nodes)}
    scorer = IncrementalHOGScorer(paths, nodes, 2, groups, constraint=constraint)
    start = scorer.score()
    order, loglh, log = scorer.apply_moves([(nodes[0], 1), (nodes[1], 1), (nodes[2], 0)])
    moved = {**groups, nodes[0]: 1, nodes[1]: 1, nodes[2]: 0}
    assert scorer.g == moved
    fresh = IncrementalHOGScorer(paths, nodes, 2, moved, constraint=constraint).score()
    assert (order, loglh) == (fresh[0], pytest.approx(fresh[1], abs=TOLERANCE))
    scorer.revert_moves(log)
    assert scorer.g == groups
    assert scorer.score() == (start[0], pytest.approx(start[1], abs=TOLERANCE))


def best_of(search, **settings):
    runs = []
    for seed in range(3):
        np.random.seed(seed)
        runs.append(search(progress=False, **settings))
    return max(runs, key=lambda run: max(run[2]))


@pytest.mark.parametrize("search, settings", [
    (merge_split_hog_detection, {"n_rounds": 4}),
    (merge_split_hog_detection, {"n_rounds": 4, "gibbs_occupied_only": True}),
    (merge_split_hog_detection, {"n_rounds": 4, "gibbs_temperature": (5.0, 0.2)}),
    (gibbs_hog_detection, {"n_sweeps": 8}),
    (gibbs_hog_detection, {"n_sweeps": 8, "temperature": (20.0, 0.5)}),
], ids=["merge-split", "merge-split, occupied", "merge-split, annealed", "Gibbs", "Gibbs, annealed"])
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
