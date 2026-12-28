# BHOG

BHOG finds groups of nodes in data about paths: trips between places, clicks
through a website, letters in a text, chains of contacts. Nodes belong together
if paths pass through them in the same way. BHOG takes into account that paths
have memory: where a path goes next can depend on several of its last steps.

It answers two questions at once. Which nodes belong together? And how many
steps of memory do the moves between the groups have?

![Left: two paths on a network, and the model, which walks from group to group and emits a node in each. Right: communities, roles, and a second-order pattern between groups.](https://raw.githubusercontent.com/VinsRR/bhog/main/docs/model.png)

The model walks from group to group, with memory, and picks a node in each group.
This covers communities (pink), roles (blue), and patterns that only memory
reveals (green). The method is described in
[*Bayesian Detection of Mesoscale Structures in Pathway Data on Graphs*](https://arxiv.org/abs/2301.11120).

## Install

```bash
python -m pip install bhog
```

BHOG needs Python 3.10 or newer, NumPy, SciPy and tqdm.

## Example

Twelve places form three groups, x, y and z. Most of the time the next group
follows from the last two. One step at a time there is nothing to see: every
group follows every group equally often.

```python
import random

places = [["x1", "x2", "x3", "x4"], ["y1", "y2", "y3", "y4"], ["z1", "z2", "z3", "z4"]]
random.seed(1)

def trip(length=10):
    groups = [random.randrange(3), random.randrange(3)]
    while len(groups) < length:
        if random.random() < 0.9:
            groups.append((groups[-2] + groups[-1]) % 3)
        else:
            groups.append(random.randrange(3))
    return [random.choice(places[group]) for group in groups]

paths = [trip() for _ in range(100)]
paths[0]    # ['x1', 'z4', 'z4', 'y1', 'x4', 'y3', 'y2', 'z1', 'x3', 'z1']
```

BHOG finds the three groups, and the memory of two steps:

```python
from bhog import fit_bhog

hog, groups, order = fit_bhog(paths, max_order=3, max_n_groups=6)

order       # 2
groups      # {'x1': 0, 'x2': 0, 'x3': 0, 'x4': 0, 'y1': 1, ..., 'z4': 2}
```

With `max_order=1` the same call puts all places in one group.

The fitted model predicts the next step. After x and y, the rule says y:

```python
from bhog import next_step_distribution

p = next_step_distribution(hog, ["x1", "y2"])

sum(p[place] for place in places[1])    # 0.92
```

It can also generate new paths, with `hog.generate_paths(n_paths=100, path_length=10)`.

## Using your own data

**Paths** are any collection of sequences, such as a list of lists. Nodes can be
strings, numbers, or anything else that can be a key of a dictionary. For paths
that occur many times, or that are stored in a file, use `Paths`:

```python
from bhog import Paths

paths = Paths()
paths.add_path(["home", "school", "shop"], 25)     # occurs 25 times
# paths.update_from_ngram("trips.csv", last_entry_frequency=True)
```

**`max_order`** is the longest memory to consider. The data decide how much of it is
used: a higher order has to be 150 times more likely than every lower one. The
argument `eps` changes this.

**`max_n_groups`** sets the resolution. The best grouping depends on the data, and with
much data it can have many small groups. Lower the maximum for a coarser picture.

**`constraint=NetworkConstraint(nodes, edges)`** tells BHOG that paths can only follow
the edges of a known network.

**`seeds` and `n_rounds`** set the effort. BHOG returns the best grouping that it finds,
which need not be the best one there is. With `return_info=True` you also get
`per_seed_loglh`, the result of every search. If they differ, use more seeds. The
same seeds always give the same result. With about 100 nodes and 30,000 steps in all paths,
a fit takes about half a minute.

## What is in the package

| Name | What it is for |
| --- | --- |
| `fit_bhog` | find the groups and the order, and return the fitted model |
| `next_step_distribution` | the probability of every node to come next |
| `merge_split_hog_detection`, `gibbs_hog_detection`, `MH_hog_detection_incremental` | the searches: merging and splitting groups (used by `fit_bhog`), Gibbs sampling, Metropolis-Hastings |
| `IncrementalHOGScorer` | the likelihood of a grouping, updated quickly when a node moves |
| `BHOG`, `HOG` | the Bayesian model, and a model with fixed probabilities that generates paths |
| `opt_order_bayes_factors` | the order of paths between nodes, without groups |

## How the project evolved

BHOG grew out of code for another question: how much memory do paths have? The git
history shows how it developed since, and the main steps have tags.

| When | What |
| --- | --- |
| [September 2022](https://github.com/VinsRR/bhog/tree/2022-09-markov-order-code) | the Markov-order code that BHOG starts from |
| [October 2022](https://github.com/VinsRR/bhog/tree/2022-10-first-model) | the first group model; it scores every partition of a small graph |
| [January 2023](https://github.com/VinsRR/bhog/tree/arxiv-v1) | version 1 of the paper, with a Metropolis-Hastings search |
| [October 2023](https://github.com/VinsRR/bhog/tree/2023-10-prediction) | prediction of the next node |
| [2026](https://github.com/VinsRR/bhog/tree/arxiv-v2) | version 2 of the paper: much faster scoring, new searches, a package |

[HISTORY.md](https://github.com/VinsRR/bhog/blob/main/HISTORY.md) tells the whole story.

## Credits

BHOG is by Vincenzo Perri, Luka V. Petrović and Ingo Scholtes.

Parts of the package come from the code that Luka V. Petrović and Ingo Scholtes wrote
for [*Learning the Markov Order of Paths in Graphs*](https://doi.org/10.1145/3485447.3512091)
(ACM Web Conference 2022), published as
[Bayesian Multi-Order Networks](https://doi.org/10.5281/zenodo.4809434): the container
for paths, the constraints, the transition counts, and the multi-order network model
with the selection of its order. [NOTICE](https://github.com/VinsRR/bhog/blob/main/NOTICE)
lists the files.

The merge-split search is inspired by T. P. Peixoto,
[*Merge-split Markov chain Monte Carlo for community detection*](https://doi.org/10.1103/PhysRevE.102.012305)
(Physical Review E, 2020).

## Citing

```bibtex
@article{perri2023bayesian,
  title   = {Bayesian Detection of Mesoscale Structures in Pathway Data on Graphs},
  author  = {Perri, Vincenzo and Petrovi{\'c}, Luka V. and Scholtes, Ingo},
  journal = {arXiv preprint arXiv:2301.11120},
  year    = {2023}
}
```

If you use the order selection without groups, please cite Petrović and Scholtes (2022).

## Development

```bash
git clone https://github.com/VinsRR/bhog && cd bhog
python -m pip install -e ".[dev]"
python -m pytest
ruff check src tests benchmarks
```

The tests compare the fast scorer with a slow and direct computation, move by move.

## License

MIT, except for the parts that come from Bayesian Multi-Order Networks, which are under
CC BY 4.0. See [LICENSE](https://github.com/VinsRR/bhog/blob/main/LICENSE) and
[NOTICE](https://github.com/VinsRR/bhog/blob/main/NOTICE).
