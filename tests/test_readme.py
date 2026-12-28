"""The example in the README runs, and gives the results that it shows."""

import re
from pathlib import Path

import pytest

README = Path(__file__).parents[1] / "README.md"


def test_example():
    text = README.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert len(blocks) == 4
    names = {}
    for block in blocks[:3]:
        exec(block, names)
    assert f"paths[0]    # {names['paths'][0]}" in text
    assert f"order       # {names['order']}" in text and names["order"] == 2
    assert names["groups"] == {place: group for group, places in enumerate(names["places"])
                               for place in places}
    probability = sum(names["p"][place] for place in names["places"][1])
    assert f"# {probability:.2f}\n" in text

    # what the text says next to the code
    from bhog import fit_bhog
    assert set(fit_bhog(names["paths"], max_order=1, max_n_groups=6)[1].values()) == {0}
    assert names["hog"].generate_paths(n_paths=100, path_length=10).total_number() == 100

    exec(blocks[3], names)
    assert names["paths"].path_counter(["home", "school", "shop"]) == 25


def test_version():
    tomllib = pytest.importorskip("tomllib")    # Python 3.11 and newer
    import bhog
    metadata = tomllib.loads((README.parent / "pyproject.toml").read_text(encoding="utf-8"))
    assert metadata["project"]["version"] == bhog.__version__
    citation = (README.parent / "CITATION.cff").read_text(encoding="utf-8")
    assert f"\nversion: {bhog.__version__}\n" in citation
