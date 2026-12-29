"""Restricting the transitions to the edges of a network."""

import pytest

from bhog import (
    Constraint,
    IncrementalHOGScorer,
    NetworkConstraint,
    NoConstraint,
    Paths,
    fit_bhog,
)

EDGES = [("a", "b"), ("b", "c"), ("c", "a"), ("a", "c")]


def test_edges_from_an_iterator_and_with_duplicates():
    expected = NetworkConstraint("abc", EDGES)
    assert NetworkConstraint("abc", (edge for edge in EDGES)) == expected
    assert NetworkConstraint("abc", [list(edge) for edge in EDGES + EDGES]) == expected
    paths = Paths(["abcabc", "acab"])
    score = IncrementalHOGScorer(paths, paths.nodes, 1, {"a": 0, "b": 1, "c": 1},
                                 constraint=expected).score()
    for edges in ((edge for edge in EDGES), EDGES + EDGES, set(EDGES)):
        assert IncrementalHOGScorer(
            paths, paths.nodes, 1, {"a": 0, "b": 1, "c": 1},
            constraint=NetworkConstraint("abc", edges)).score() == pytest.approx(score)


def test_what_can_follow():
    network = NetworkConstraint("abcd", EDGES)
    assert network.future_of(()) == ["a", "b", "c", "d"]
    assert network.future_of(("b", "a")) == ["b", "c"]
    assert network.future_of(("d",)) == []
    assert network.check(("a",), "c") and not network.check(("b",), "a")
    assert NoConstraint("ab").future_of(("a",)) == ["a", "b"]


def test_adjacency_matrix():
    matrix, index = NetworkConstraint("cab", EDGES).adjacency_matrix(1)
    assert index == {"a": 0, "b": 1, "c": 2}
    assert matrix.toarray().tolist() == [[0, 1, 1], [0, 0, 1], [1, 0, 0]]


def test_network_between_groups():
    network = NetworkConstraint("abc", EDGES).relabel_nodes({"a": 0, "b": 1, "c": 1})
    assert network == NetworkConstraint([0, 1], [(0, 1), (1, 1), (1, 0)])


def test_relabeled_constraint_keeps_its_mode():
    for mode in ("safe", "performance"):
        for constraint in (NoConstraint("abc", mode), NetworkConstraint("abc", EDGES, mode)):
            assert constraint.relabel_nodes({"a": 0, "b": 1, "c": 1})._mode == mode


def test_degrees_of_freedom():
    # every possible history has one free parameter less than it has possible futures
    for constraint in (Constraint("abcd"), NoConstraint("abcd"), NetworkConstraint("abcd", EDGES)):
        for order in range(4):
            futures = [len(constraint.future_of(history))
                       for history in constraint.all_paths_of_length(order, up_to=True)]
            assert constraint.degrees_of_freedom(order) == sum(n - 1 for n in futures if n > 0)


def test_network_that_does_not_fit_the_paths():
    with pytest.raises(ValueError, match="from 'b' to 'a', but the network"):
        fit_bhog(Paths(["abab"]), 1, 2, constraint=NetworkConstraint("ab", [("a", "b")]))
    with pytest.raises(ValueError, match="no path visits 1 nodes of the network constraint, such as 'c'"):
        fit_bhog(Paths(["abab"]), 1, 2, constraint=NetworkConstraint(
            "abc", [("a", "b"), ("b", "a"), ("b", "c")]))
