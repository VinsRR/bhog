"""The notebook in examples/ runs, and shows what its text says."""

import contextlib
import importlib
import io
import json
import warnings
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).parents[1] / "examples" / "introduction.ipynb"


def same_groups(groups, *expected):
    found = {}
    for node, group in groups.items():
        found.setdefault(group, set()).add(node)
    return sorted(map(sorted, found.values())) == sorted(map(sorted, expected))


def test_notebook(monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    monkeypatch.chdir(NOTEBOOK.parent)    # the notebook uses the files next to it
    monkeypatch.syspath_prepend(NOTEBOOK.parent)
    methods = importlib.import_module("compare")
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    names, compared = {}, []
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*non-(interactive|GUI)")    # plt.show()
            exec("".join(cell["source"]), names)
        stored = "".join(line for output in cell["outputs"] if output["output_type"] == "stream"
                         for line in output["text"])
        assert printed.getvalue() == stored
        if "\ncompare(" in "\n" + "".join(cell["source"]):
            compared.append([names[name] for name in ("paths", "groups", "order")])
    methods.plt.close("all")

    # communities, roles, memory: BHOG finds the groups and the steps of memory every time
    xyz = names["nodes"].values()
    *made_up, (_, letters, steps) = compared
    assert [order for _, _, order in made_up] == [1, 1, 2]
    assert all(same_groups(groups, *xyz) for _, groups, _ in made_up)
    vowels, consonants = "aehiou", "bcdfgjlmnpqrstvxz"
    assert same_groups(letters, vowels, consonants) and steps == 3
    _, one_step, _ = names["fit_bhog"](names["words"], max_order=1, max_n_groups=2)
    assert same_groups(one_step, vowels.replace("h", ""), consonants + "h")

    # the other methods, where they are installed
    everything = [node for group in xyz for node in group]
    if methods.infomap:
        found = [methods.infomap_groups(paths) for paths, _, _ in made_up]
        assert same_groups(found[0], *xyz)
        assert same_groups(found[1], everything) and same_groups(found[2], everything)
        assert same_groups(methods.infomap_groups(names["words"]), "x",
                           (vowels + consonants).replace("x", ""))
    if methods.gt:
        found = [methods.sbm_groups(paths, 6) for paths, _, _ in made_up]
        assert same_groups(found[0], *xyz) and same_groups(found[1], *xyz)
        assert same_groups(found[2], everything)
        assert same_groups(methods.sbm_groups(names["words"], 2),
                           vowels.replace("h", ""), consonants + "h")
