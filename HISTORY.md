# How BHOG came about

BHOG grew out of code for a simpler question. Luka V. Petrović and Ingo Scholtes asked
how much memory paths have: does the next step depend only on the current node, or also
on the nodes before it? BHOG asks this about groups of nodes, and finds the groups at the
same time.

The code was written in a private repository, next to experiments, data and drafts of the
paper. This repository has the history of the model and its tests, with the original
authors and dates. [How this history was made](#how-this-history-was-made) says what was
changed and left out.

| Tag | What is new | How the groups are found |
| --- | --- | --- |
| [`2022-09-markov-order-code`](https://github.com/VinsRR/bhog/tree/2022-09-markov-order-code) | The order of paths, without groups | |
| [`2022-10-first-model`](https://github.com/VinsRR/bhog/tree/2022-10-first-model) | Groups that emit nodes | Scores every partition |
| [`arxiv-v1`](https://github.com/VinsRR/bhog/tree/arxiv-v1) | | Moves single nodes; tries merging and splitting groups |
| [`2023-10-prediction`](https://github.com/VinsRR/bhog/tree/2023-10-prediction) | Prediction of the next node | Asks for strong evidence before it raises the order |
| [`2024-09-parallel-chains`](https://github.com/VinsRR/bhog/tree/2024-09-parallel-chains) | | Runs several searches at the same time |
| [`arxiv-v2`](https://github.com/VinsRR/bhog/tree/arxiv-v2) | A package that fits a model in one call | Updates the score instead of recomputing it; new searches |

## September 2022: the order of paths

The starting point is the code of *Learning the Markov Order of Paths in Graphs*, by
Petrović and Scholtes (ACM Web Conference 2022). It has a container for paths, constraints
that say which steps a network allows, a count of all transitions, and a Bayesian
multi-order network model. The model gives the marginal likelihood of paths for every
order, and Bayes factors choose between the orders.

[NOTICE](NOTICE) says which files of the package still contain parts of that code, and each
of these files says so at the top.

## September and October 2022: groups

Vincenzo Perri simplified the code and put groups on top of it. Two steps made this
possible: transitions between nodes can be relabeled as transitions between groups, and an
emission model gives the probability of every node in its group. Luka V. Petrović added
models with fixed probabilities, sampling from the posterior, and tests.

On 3 October the model could generate paths, and a first search scored every partition of a
small graph.

## October 2022 to January 2023: searching for groups

Scoring every partition soon becomes impossible: 15 nodes already have more than a billion
partitions. Petrović wrote a Metropolis-Hastings search that moves one node at a time.

In December the work went on in two branches. Petrović tried moves that merge, split and
recombine whole groups. Perri added searches that keep the order or the groups fixed. The
branches were merged on 15 December, and
[version 1 of the paper](https://arxiv.org/abs/2301.11120v1) followed in January 2023.

## 2023 and 2024: prediction, and parallel searches

Perri brought the Bayes factors into the search: a higher order has to be 150 times more
likely than every lower one. The model learned to predict the next node of a path, first
the group and then the node in the group. In 2024, several searches could run in parallel.

## 2026: a package, and version 2 of the paper

Until then, the search computed the score of a partition from scratch for every move, even
though a move changes the group of only one node. Now it keeps the counts behind the score
and updates only those that the move touches. On contact data with 75 to 126 nodes, this
makes a move 19 to 33 times faster and gives the same results.
[`benchmarks/speed.py`](benchmarks/speed.py) makes this comparison on generated paths.

This left time for better searches. Gibbs sampling looks at all groups before it moves a
node. Merging and splitting groups, tried in 2022, came back in a new form, inspired by
[Peixoto (2020)](https://doi.org/10.1103/PhysRevE.102.012305). The searches compare
partitions by their most likely order again, as before 2023. The Bayes factors then choose
the order of the best partition.

The code became the package `bhog`. The experiments in version 2 of the paper use it in the
state of the tag `arxiv-v2`. The [changelog](CHANGELOG.md) lists what has changed since.

## How this history was made

Most commits in the private repository are about experiments and the paper. 33 commits
changed the model code, and 29 of them are here.

- **Authors and dates** are the original ones. The first commit is an exception. In the
  private repository Perri added these files; here the commit names Petrović as the author
  and Scholtes as co-author, because it is their code.
- **Messages** were rewritten to say what each commit does to the model code. They end with
  the number of the original commit.
- **Files** are at the top of the repository until 2026, although some were in subfolders,
  and all have the same line endings.
- **Four commits are left out**: one half of a renaming, one that only added a comment, and
  an edit together with the commit that undid it four minutes later. The merge of December 2022 leaves out small
  edits to three files, because the later versions go on without them.
- **The commits of 2026** were written at the end of that year, from the finished package.
  They show the order of the work, not its dates.

## Running an old version

```bash
git switch --detach 2023-10-prediction
python -m pytest test.py
```

The oldest version has no tests. Those of all other tagged versions still passed in
December 2026; `2024-09-parallel-chains` also needs the package `pathos`. Before the tag
`arxiv-v2` there is nothing to install: run Python in the folder with the files.
