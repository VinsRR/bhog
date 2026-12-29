"""The container for paths."""

import numpy as np
import pytest

from bhog import Paths


def as_dict(paths):
    return {path: paths.path_counter(path) for path in paths.iter_paths()}


def test_paths_from_any_kind_of_sequence():
    expected = {("a", "b"): 2, ("b", "c", "a"): 1}
    assert as_dict(Paths([("a", "b"), ["a", "b"], "bca"])) == expected
    assert as_dict(Paths(iter([("a", "b"), "ab", ["b", "c", "a"]]))) == expected
    copy = Paths(Paths([("a", "b"), ("a", "b"), ("b", "c", "a")]))
    assert as_dict(copy) == expected
    assert copy.nodes == ["a", "b", "c"]
    assert repr(copy) == "<Paths: 3 paths over 3 nodes>"


def test_empty_path():
    with pytest.raises(ValueError, match="at least one node"):
        Paths([()])


def test_asking_for_a_path_does_not_add_it():
    paths = Paths([(1, 2)])
    assert paths.path_counter((3, 4)) == paths.path_counter((1, 2, 3)) == 0
    assert paths.paths_of_length(7) == []
    assert paths.lengths() == [1]
    assert as_dict(paths) == {(1, 2): 1}


def test_paths_come_out_in_a_fixed_order():
    paths = Paths([(3, 1, 2), (2, 1), (1, 2), (2, 1)])
    assert list(paths.iter_paths()) == [(2, 1), (1, 2), (3, 1, 2)]


def test_removing_paths():
    paths = Paths([(1, 2), (1, 2), (2, 3, 4)])
    paths.remove_path((1, 2))
    assert as_dict(paths) == {(1, 2): 1, (2, 3, 4): 1}
    paths.remove_path((1, 2))
    assert as_dict(paths) == {(2, 3, 4): 1}
    assert paths.nodes == [2, 3, 4] and paths.total_number() == 1
    with pytest.raises(ValueError, match="cannot remove 2"):
        paths.remove_path((2, 3, 4), n=2)


@pytest.mark.parametrize("text", ["a,b,c\nx,y,zeta", "a,b,c\n\nx,y,zeta\n", "a,b,c\r\nx,y,zeta\r\n"],
                         ids=["no newline at the end", "empty line", "Windows line ends"])
def test_reading_a_file(tmp_path, text):
    file = tmp_path / "paths.ngram"
    file.write_bytes(text.encode())
    paths = Paths()
    paths.update_from_ngram(file)
    assert as_dict(paths) == {("a", "b", "c"): 1, ("x", "y", "zeta"): 1}


def test_reading_a_file_with_frequencies(tmp_path):
    file = tmp_path / "paths.tsv"
    file.write_text("a\tb\t3\nb\tc\ta\t2.0\nc\ta\t0.5\n")
    paths = Paths()
    paths.update_from_ngram(file, splitter="\t", last_entry_frequency=True)
    assert as_dict(paths) == {("a", "b"): 3, ("b", "c", "a"): 2, ("c", "a"): 0.5}
    assert isinstance(paths.path_counter(("b", "c", "a")), int)


def test_train_test_split():
    paths = Paths([(1, 2)] * 40 + [(2, 3, 1)] * 60)
    train, test = paths.train_test_split(0.8)
    assert {p: train.path_counter(p) + test.path_counter(p) for p in paths.iter_paths()} == as_dict(paths)
    assert 70 <= train.total_number() <= 90
    np.random.seed(0)
    again, _ = paths.train_test_split(0.8)
    assert as_dict(again) == as_dict(train)


def test_split_of_fractional_counts():
    paths = Paths()
    paths.add_path("ab", 2.5)
    splits = [paths.train_test_split(0.8) for _ in range(2000)]
    assert all(train.total_number() + test.total_number() == 2.5 for train, test in splits)
    assert np.mean([train.total_number() for train, _ in splits]) == pytest.approx(2, abs=0.05)


def test_statistics_of_paths(capsys):
    Paths([(1, 2), (1, 2), (2, 1), (1, 2, 3, 4)]).print_stats()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "total number of paths: 4"
    assert [line.split()[0] for line in lines[3:]] == ["1", "3"]
    Paths().print_stats()
    assert "total number of paths: 0" in capsys.readouterr().out
