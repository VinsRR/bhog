"""Fitting a BHOG model and predicting the next node.

This is the high-level entry point an external user needs:

    fit_bhog(paths, max_order, max_n_groups)   -> (hog, node_to_group, order)
    next_step_distribution(hog, history, node_to_index) -> P(next node | history)

`fit_bhog` searches the partition space with the fast merge-split optimizer
(`bhog.inference`, same objective as the reference implementation), selects the
Markov order, and returns the posterior-expected HOG model (Bayesian-consensus
transition matrices + expected emission probabilities) trained on `paths`.

`next_step_distribution` combines the group-transition matrices with the
emission probabilities, backing off to lower orders on unseen group histories
and ignoring history nodes that were not seen during training.
"""

import numpy as np

from .paths import Paths                                    # noqa: F401
from .constraint import NoConstraint, NetworkConstraint
from .transition_counts import Transitions
from .hogdynamics import BHOG
from .inference import (merge_split_hog_detection, IncrementalHOGScorer,
                        order_by_bayes_factor)
from .paths import canonical_nodes as _canonical_nodes


def fit_bhog(paths_train, max_order, max_n_groups, constraint=None,
             n_rounds=12, seeds=3, start_B=2, seed_base=0,
             group_alpha_0=1.0, emissions_alpha_0=1.0,
             force_order=None, node_to_group=None, return_info=False):
    """Infer (partition, order) on `paths_train` with the fast optimizer, then
    build the posterior-expected HOG model from the training paths.

    Returns (hog, node_to_group, order), or (hog, node_to_group, order, info)
    when `return_info` -- `info` records everything a run needs to be described
    in a results file (per-order marginal likelihoods, both order-selection
    rules, the search budget and the prior).

    Configuration switches (all defaulting to the paper's setting, so existing
    callers are unaffected):

    `force_order`      build the group dynamics at exactly this Markov order
                       instead of the one the search selected. `force_order=1`
                       is the first-order ablation (BHOG-K1): the partition is
                       still searched under `max_order`, unless `max_order` is
                       also 1, in which case the whole fit is first-order.
    `node_to_group`    skip the partition search entirely and condition on this
                       partition. Combined with `force_order` this gives the
                       exact memory ablation: identical partition, identical
                       emissions, only the order of the group dynamics differs.
    `seed_base`        restarts use seeds `seed_base+1 .. seed_base+seeds`, so
                       independent repetitions of the same fit are addressable.
    `group_alpha_0` /  Dirichlet concentration of the group dynamics / the node
    `emissions_alpha_0` emissions, used both in the search objective and in the
                       posterior-expected model that is returned.
    """
    nodes = _canonical_nodes(paths_train._nodes)
    seeds_used = list(range(seed_base + 1, seed_base + seeds + 1))
    if node_to_group is not None:
        z = dict(node_to_group)
        k, per_seed, best_ll = None, [], None
    else:
        best = (-np.inf, None, None)
        per_seed = []
        for s in seeds_used:
            rng = np.random.RandomState(s)
            st = {n: int(rng.randint(start_B)) for n in nodes}
            np.random.seed(s)
            k, z, ll = merge_split_hog_detection(
                paths_train, constraint, max_order, max_n_groups,
                start_node_to_group=st, n_rounds=n_rounds,
                gibbs_occupied_only=True,
                group_alpha_0=group_alpha_0,
                emissions_alpha_0=emissions_alpha_0, progress=False)
            per_seed.append(float(max(ll)))
            if max(ll) > best[0]:
                best = (max(ll), k, dict(z))
        best_ll, k, z = best

    # Per-order marginal likelihoods at the selected partition: this is what
    # both order-selection rules read, and what the results files record. Only
    # scored when a caller asks for it (or when there was no search to take the
    # order from), so the default path costs exactly what it did before.
    LH = order_argmax = order_bf = None
    if return_info or k is None:
        LH = IncrementalHOGScorer(
            paths_train, nodes, max_order, z, group_alpha_0=group_alpha_0,
            emissions_alpha_0=emissions_alpha_0,
            constraint=constraint).per_order_loglh()
        order_argmax = int(np.argmax(LH))
        order_bf = int(order_by_bayes_factor(LH, eps=150))
        if k is None:
            k, best_ll = order_argmax, float(max(LH))

    order = int(k if force_order is None else force_order)
    if isinstance(constraint, NetworkConstraint):
        group_constraint = constraint.relabel_nodes(z)
    else:
        group_constraint = NoConstraint(set(z.values()))
    bhog = BHOG(group_K=order, group_constraint=group_constraint,
                node_to_group=z, group_alpha_0=group_alpha_0,
                emissions_alpha_0=emissions_alpha_0)
    t = Transitions(order)
    t.add_paths(paths_train)
    bhog.HOGDynamics.observe_transitions(t.relabel_nodes(z))
    bhog.node_emissions.observe_paths(paths_train)
    hog = bhog.generate_hog_BaCon()          # posterior-expected model
    if not return_info:
        return hog, z, order
    info = {
        "order_used": order,
        "order_search_argmax": order_argmax,
        "order_bayes_factor_150": order_bf,
        "forced_order": force_order,
        "per_order_loglh": None if LH is None else [float(v) for v in LH],
        "best_loglh": None if best_ll is None else float(best_ll),
        "per_seed_loglh": per_seed,
        "B": len(set(z.values())),
        "max_order": max_order, "max_n_groups": max_n_groups,
        "n_rounds": n_rounds, "seeds": seeds_used,
        "searched": node_to_group is None,
        "group_alpha_0": float(group_alpha_0),
        "emissions_alpha_0": float(emissions_alpha_0),
    }
    return hog, z, order, info


# backwards-compatible alias (earlier experiment scripts used this name)
infer_bhog = fit_bhog


def next_step_distribution(hog, hist, node_to_index):
    """P(next node | hist) = sum_g P(next group = g | group history) * P(node | g),
    using the expected transition matrices and emission probabilities."""
    em = hog.emission_model
    mon = hog.multi_order_network
    K = mon.max_order
    # drop history nodes unseen in training (they have no group); the remaining
    # known suffix drives the prediction, with order-backoff below.
    hist_groups = tuple(em.node_to_group[n] for n in hist if n in em.node_to_group)
    q = np.zeros(len(node_to_index))
    # back off to lower orders until the group-history has been seen (order 0,
    # the marginal, always exists); avoids returning zero mass on novel prefixes.
    row_index = None
    order = min(len(hist_groups), K)
    while order >= 0:
        key = hist_groups[len(hist_groups) - order:] if order > 0 else tuple()
        row_index = mon.hon_node_to_id[order].get(key)
        if row_index is not None:
            break
        order -= 1
    if row_index is None:
        return q
    Trow = np.asarray(mon.Tmats[order][row_index].todense()).ravel()
    for group, probs in em.group_to_node_to_probabilities.items():
        g_idx = mon.node_to_id[group]
        pg = Trow[g_idx]
        if pg == 0:
            continue
        for node, pe in probs.items():
            q[node_to_index[node]] += pg * pe
    return q
