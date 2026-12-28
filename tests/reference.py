"""The slow, direct computation that the fast scorer has to agree with."""

from collections import Counter

from bhog.hogdynamics import BHOG
from bhog.transition_counts import TransitionsEMS


def make_reference(paths, nodes, max_order, constraint, group_alpha_0=1.0, emissions_alpha_0=1.0):
    """Return a function that gives the log-likelihood of a grouping for every order.

    It does what the reference search does for each proposal: relabel all
    transitions, build the model of every order from scratch, and sum over all
    counts.
    """
    transitions = TransitionsEMS(max_order=max_order, constraint_for_safety=constraint)
    transitions.add_paths(paths)
    counts = transitions._stationary_transitions[0][()]
    node_counters = Counter({node: counts[node] for node in nodes})

    def per_order_loglh(node_to_group):
        group_transitions = transitions.relabel_nodes(node_to_group)
        group_constraint = constraint.relabel_nodes(node_to_group)
        return [
            BHOG(
                order,
                group_constraint=group_constraint,
                node_to_group=node_to_group,
                group_alpha_0=group_alpha_0,
                emissions_alpha_0=emissions_alpha_0,
            ).loglh_transitions(
                group_transitions.get_transitions_max_order(order),
                node_counters=node_counters,
            )
            for order in range(max_order + 1)
        ]

    return per_order_loglh
