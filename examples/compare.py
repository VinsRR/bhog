"""Compare the groups that BHOG finds with those of two other methods, in one picture.

InfoMap and the stochastic block model (SBM) are optional:

    pip install infomap
    conda install -c conda-forge graph-tool

Both get a network: how often the paths go from one node to another, in single steps.
"""

from collections import Counter

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

try:
    import infomap
except ImportError:
    infomap = None
try:
    import graph_tool.all as gt
except ImportError:
    gt = None

COLORS = ListedColormap(["#84b9f3", "#f7a27a", "#6fd3bd", "#f7cc6b", "#f4b0cb", "#b3a4f0"])


def count_steps(paths):
    return Counter(step for path in paths for step in zip(path, path[1:]))


def infomap_groups(paths):
    "The best of 100 trials. InfoMap chooses the number of groups."
    steps = count_steps(paths)
    nodes = sorted({node for step in steps for node in step})
    network = infomap.Infomap(directed=True, num_trials=100, seed=1, silent=True)
    for (a, b), count in steps.items():
        network.add_link(nodes.index(a), nodes.index(b), count)
    network.run()
    return {nodes[i]: group for i, group in network.get_modules().items()}


def sbm_groups(paths, max_n_groups):
    "The best of 10 fits of the degree-corrected SBM, which chooses the number of groups."
    links = [(a, b, count) for (a, b), count in count_steps(paths).items()]
    network = gt.Graph(links, hashed=True, eprops=[("count", "int")])
    gt.seed_rng(1)
    fits = [gt.minimize_blockmodel_dl(network, state_args={"eweight": network.ep["count"]},
                                      multilevel_mcmc_args={"B_max": max_n_groups})
            for _ in range(10)]
    best = min(fits, key=lambda fit: fit.entropy()).get_blocks()
    return {network.vp.ids[v]: best[v] for v in network.vertices()}


def compare(paths, bhog_groups, max_n_groups=6):
    "One row per method, one column per node. Same color and number: same group."
    nodes = sorted(bhog_groups, key=lambda node: (bhog_groups[node], node))
    rows = {"BHOG": bhog_groups,
            "SBM": sbm_groups(paths, max_n_groups) if gt else None,
            "InfoMap": infomap_groups(paths) if infomap else None}

    fig, ax = plt.subplots(figsize=(8, 1.5))
    for y, groups in enumerate(rows.values()):
        if groups is None:
            ax.text(len(nodes) / 2, y + 0.5, "not installed", ha="center", va="center",
                    color="#666666")
            continue
        numbers = {}    # number the groups from left to right
        row = [numbers.setdefault(groups[node], len(numbers)) for node in nodes]
        ax.pcolormesh(range(len(nodes) + 1), [y, y + 1], [row], cmap=COLORS, vmin=-0.5,
                      vmax=5.5, edgecolors="white", linewidth=2)
        for x, number in enumerate(row):
            ax.text(x + 0.5, y + 0.5, number, ha="center", va="center", fontsize=9)
    ax.set_xticks([x + 0.5 for x in range(len(nodes))], nodes)
    ax.set_yticks([y + 0.5 for y in range(len(rows))], rows)
    ax.set_ylim(len(rows), 0)
    ax.set_xlim(0, len(nodes))
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    plt.show()
