"""Fitting a BHOG model in one call, and predicting the next node.

`fit_bhog` searches for the best partition with merge-split moves, selects the
Markov order with Bayes factors, and returns the expected model under the
posterior: expected transition probabilities between groups, and expected
probabilities of the nodes in each group.

`next_step_distribution` combines the two into the probability of the next node.
"""

import numpy as np

from .constraint import NetworkConstraint, NoConstraint
from .hogdynamics import BHOG
from .inference import IncrementalHOGScorer, merge_split_hog_detection, order_by_bayes_factor
from .paths import Paths
from .transition_counts import Transitions


def fit_bhog(paths, max_order, max_n_groups, constraint=None,
             n_rounds=12, seeds=3, start_B=2, seed_base=0,
             group_alpha_0=1.0, emissions_alpha_0=1.0, eps=150,
             force_order=None, node_to_group=None, return_info=False):
    """Find groups of nodes and the Markov order of the moves between them.

    `paths`            a `Paths` object, or any collection of sequences of nodes.
    `max_order`        the longest memory to consider.
    `max_n_groups`     the largest number of groups to consider.
    `constraint`       a `NetworkConstraint` if only some transitions between
                       nodes are possible.
    `n_rounds`         rounds of the merge-split search.
    `seeds`            how many searches to run, each from another random start;
                       the best result counts. More of them, or more rounds, make
                       it less likely to miss a better partition.
    `start_B`          number of groups in the random partitions at the start.
    `seed_base`        the searches use the seeds `seed_base + 1`, `seed_base + 2`,
                       and so on. The same seeds always give the same result, and
                       the global random state of numpy is left alone.
    `group_alpha_0`,   concentration of the Dirichlet priors for the transitions
    `emissions_alpha_0` between groups and for the nodes in a group. 1 is the
                       uniform prior.
    `eps`              how many times more likely an order has to be than every
                       lower order to be selected. The default of 150 stands for
                       "very strong" evidence (Kass and Raftery 1995); 1 gives
                       the highest order that beats all lower ones.
    `force_order`      use this order for the model, whatever the evidence.
    `node_to_group`    use this partition instead of searching for one.
    `return_info`      also return a dictionary that describes the fit: the
                       log-likelihood of every order, the result of every search,
                       and the settings.

    Returns `(hog, node_to_group, order)`, and the dictionary if asked for. `hog`
    is the fitted model; it can generate paths, and `next_step_distribution`
    predicts with it. Groups are numbered from 0.
    """
    if not isinstance(paths, Paths):
        paths = Paths(paths)
    nodes = paths.nodes
    if not nodes:
        raise ValueError("there are no paths to fit")
    alphas = dict(group_alpha_0=group_alpha_0, emissions_alpha_0=emissions_alpha_0)

    searched = node_to_group is None
    seeds_used, per_seed = [], []
    if searched:
        best_loglh = -np.inf
        for seed in range(seed_base + 1, seed_base + seeds + 1):
            rng = np.random.RandomState(seed)
            start = {node: rng.randint(min(start_B, max_n_groups)) for node in nodes}
            _, groups, trace = merge_split_hog_detection(
                paths, constraint, max_order, max_n_groups, start_node_to_group=start,
                n_rounds=n_rounds, seed=seed, **alphas)
            seeds_used.append(seed)
            per_seed.append(float(max(trace)))
            if per_seed[-1] > best_loglh:
                best_loglh, best = per_seed[-1], groups
        # number the groups from 0, in the order in which the nodes meet them
        number = {}
        for node in nodes:
            number.setdefault(best[node], len(number))
        node_to_group = {node: number[best[node]] for node in nodes}
    else:
        node_to_group = dict(node_to_group)

    per_order_loglh = IncrementalHOGScorer(
        paths, nodes, max_order, node_to_group, constraint=constraint, **alphas).per_order_loglh()
    selected = order_by_bayes_factor(per_order_loglh, eps)
    order = selected if force_order is None else force_order

    if isinstance(constraint, NetworkConstraint):
        group_constraint = constraint.relabel_nodes(node_to_group)
    else:
        group_constraint = NoConstraint(set(node_to_group.values()))
    bhog = BHOG(order, group_constraint, node_to_group, **alphas)
    transitions = Transitions(order)
    transitions.add_paths(paths)
    bhog.HOGDynamics.observe_transitions(transitions.relabel_nodes(node_to_group))
    bhog.node_emissions.observe_paths(paths)
    hog = bhog.generate_hog_BaCon()
    if not return_info:
        return hog, node_to_group, order

    info = {
        "order": order,
        "order_bayes_factor": selected,
        "order_most_likely": int(np.argmax(per_order_loglh)),
        "force_order": force_order,
        "per_order_loglh": per_order_loglh,
        "best_loglh": max(per_order_loglh),
        "per_seed_loglh": per_seed,
        "n_groups": len(set(node_to_group.values())),
        "searched": searched,
        "seeds": seeds_used,
        "n_rounds": n_rounds,
        "max_order": max_order,
        "max_n_groups": max_n_groups,
        "eps": eps,
        **alphas,
    }
    return hog, node_to_group, order, info


def next_step_distribution(hog, history, node_to_index=None):
    """The probability of every node to come next after `history`.

    It sums, over the groups that may follow, the probability of the group given
    the groups in the history times the probability of the node in that group.
    Nodes in the history that the model does not know are skipped. If the model
    has not seen the groups of the history in this order, it uses a shorter
    history.

    Returns a dictionary, or an array if `node_to_index` gives the position of
    each node. The probabilities refer to groups: a `NetworkConstraint` rules out
    groups that cannot be reached, not single nodes within them.
    """
    emissions = hog.emission_model
    dynamics = hog.multi_order_network
    groups = tuple(emissions.node_to_group[n] for n in history if n in emissions.node_to_group)

    # order 0, the empty history, always exists
    for order in range(min(len(groups), dynamics.max_order), -1, -1):
        row = dynamics.hon_node_to_id[order].get(groups[len(groups) - order:])
        if row is not None:
            break
    to_group = np.asarray(dynamics.Tmats[order][row].todense()).ravel()

    probability = {}
    for group, nodes in emissions.group_to_node_to_probabilities.items():
        p_group = to_group[dynamics.node_to_id[group]]
        for node, p_node in nodes.items():
            probability[node] = float(p_group * p_node)
    if node_to_index is None:
        return probability
    out = np.zeros(len(node_to_index))
    for node, p in probability.items():
        out[node_to_index[node]] = p
    return out
