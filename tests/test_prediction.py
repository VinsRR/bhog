"""Fitting a model in one call, and predicting the next node."""

import numpy as np
import pytest
from data import GROUPS, hidden_order_paths, same_partition, walks_on_graph

from bhog import NetworkConstraint, Paths, fit_bhog, next_step_distribution

INDEX = {node: i for i, node in enumerate(GROUPS)}      # x0..x3, y0..y3, z0..z3


@pytest.fixture(scope="module")
def paths():
    return hidden_order_paths()


@pytest.fixture(scope="module")
def fit(paths):
    return fit_bhog(paths, max_order=3, max_n_groups=6)


def group_probabilities(p):
    return p.reshape(3, 4).sum(axis=1)


def test_fit_finds_the_groups_and_the_order(fit):
    _, groups, order = fit
    assert order == 2
    assert same_partition(groups, GROUPS)


def test_prediction_follows_the_planted_rule(fit):
    hog, *_ = fit
    for a, b in [("x", "y"), ("y", "y"), ("z", "y"), ("z", "x")]:
        p = next_step_distribution(hog, ("x3", f"{a}0", f"{b}2"), INDEX)
        assert p.sum() == pytest.approx(1)
        planted = ("xyz".index(a) + "xyz".index(b)) % 3
        assert group_probabilities(p)[planted] > 0.85


def test_prediction_with_little_or_unknown_history(fit):
    hog, *_ = fit
    # one step of memory says little about the next group (about 33 paths start in each)
    np.testing.assert_allclose(
        group_probabilities(next_step_distribution(hog, ("x0",), INDEX)), 1 / 3, atol=0.2)
    # nodes that were never seen are left out of the history
    np.testing.assert_array_equal(
        next_step_distribution(hog, ("new", "x0", "newer"), INDEX),
        next_step_distribution(hog, ("x0",), INDEX))
    assert next_step_distribution(hog, (), INDEX).sum() == pytest.approx(1)


def test_given_partition_and_order(paths):
    hog, groups, order, info = fit_bhog(
        paths, 3, 6, node_to_group=GROUPS, force_order=1, return_info=True)
    assert groups == GROUPS and order == 1
    assert not info["searched"]
    # without the second step of memory the planted rule is gone
    p = next_step_distribution(hog, ("x0", "y0"), INDEX)
    np.testing.assert_allclose(group_probabilities(p), 1 / 3, atol=0.1)


def test_groups_are_numbered_from_zero(fit):
    _, groups, _ = fit
    assert list(groups) == sorted(GROUPS)
    assert groups == GROUPS                 # x comes first, then y, then z
    assert {type(group) for group in groups.values()} == {int}


def test_plain_sequences_instead_of_paths(paths, fit):
    sequences = [list(path) for path in paths.iter_paths() for _ in range(paths.path_counter(path))]
    hog, groups, order = fit_bhog(sequences, max_order=3, max_n_groups=6)
    assert (groups, order) == fit[1:]
    history = ("x0", "y1")
    assert next_step_distribution(hog, history) == next_step_distribution(fit[0], history)


def test_prediction_as_a_dictionary(fit):
    hog, *_ = fit
    p = next_step_distribution(hog, ("x0", "y1"))
    assert set(p) == set(GROUPS) and sum(p.values()) == pytest.approx(1)
    np.testing.assert_array_equal([p[node] for node in INDEX],
                                  next_step_distribution(hog, ("x0", "y1"), INDEX))


def test_order_needs_strong_evidence():
    # so few steps that order 3 is the most likely by a hair
    paths = hidden_order_paths(n_paths=4, length=6)
    known = {node: GROUPS[node] for node in paths.nodes}
    *_, order, info = fit_bhog(paths, 3, 3, node_to_group=known, return_info=True)
    assert order == info["order"] == info["order_bayes_factor"] == 0
    assert info["order_most_likely"] == 3
    assert info["per_order_loglh"][3] - info["per_order_loglh"][0] < np.log(150)
    assert fit_bhog(paths, 3, 3, node_to_group=known, eps=1)[2] == 3


def test_description_of_a_fit(paths, fit):
    *_, info = fit_bhog(paths, 3, 6, return_info=True)
    assert info["searched"] and info["seeds"] == [1, 2, 3]
    assert info["n_groups"] == 3 and info["order"] == info["order_most_likely"] == 2
    assert max(info["per_seed_loglh"]) == pytest.approx(info["best_loglh"])
    assert len(info["per_order_loglh"]) == 4


def test_a_single_group(paths):
    _, groups, order = fit_bhog(paths, 2, 1, seeds=1, n_rounds=2)
    assert set(groups.values()) == {0} and order == 0


def test_nothing_to_fit():
    with pytest.raises(ValueError, match="no paths"):
        fit_bhog(Paths(), 2, 3)


def test_prediction_respects_the_graph():
    paths, edges = walks_on_graph(n_nodes=12, out_degree=2)
    constraint = NetworkConstraint(range(12), edges)
    # one group per node: only the successors of the last node can follow
    hog, _, order = fit_bhog(paths, 1, 12, constraint=constraint,
                             node_to_group={node: node for node in range(12)}, force_order=1)
    assert order == 1
    index = {node: node for node in range(12)}
    for node in paths._nodes:
        p = next_step_distribution(hog, (node,), index)
        assert set(np.flatnonzero(p)) == {t for s, t in edges if s == node}
