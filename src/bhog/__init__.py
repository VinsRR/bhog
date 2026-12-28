"""BHOG: Bayesian detection of higher-order groups in paths on graphs.

The model describes a path in two steps: a group follows from the groups
before it, with a memory of up to K steps, and each group emits a node. BHOG
finds the groups and the length of the memory by their marginal likelihood.

    from bhog import fit_bhog, next_step_distribution

    hog, node_to_group, order = fit_bhog(paths, max_order=3, max_n_groups=8)
    next_step_distribution(hog, ("a", "b"))

`paths` is any collection of sequences of nodes, or a `Paths` object.

For more control:

`bhog.inference`    the partition searches (`merge_split_hog_detection`,
                    `gibbs_hog_detection`, `MH_hog_detection_incremental`) and the
                    fast scorer they share (`IncrementalHOGScorer`)
`bhog.hogdynamics`  the model (`BHOG`, `HOG`), and the slow searches that the fast
                    ones are tested against
`bhog.bmon`         the multi-order network model of paths, without groups, and
                    the selection of its order
`bhog.constraint`   which transitions are possible (`NetworkConstraint`)
"""

from .bmon import (
    BayesMultiOrderNetwork,
    MultiOrderNetwork,
    opt_order_bayes_factors,
    probability_of_orders,
)
from .constraint import Constraint, NetworkConstraint, NoConstraint
from .hogdynamics import (
    BHOG,
    HOG,
    BayesianEmissionModel,
    EmissionModel,
    MH_hog_detection,
    exhaustive_hog_detection,
)
from .inference import (
    IncrementalHOGScorer,
    MH_hog_detection_incremental,
    gibbs_hog_detection,
    merge_split_hog_detection,
    order_by_bayes_factor,
)
from .paths import Paths, canonical_nodes
from .prediction import fit_bhog, next_step_distribution
from .transition_counts import Transitions, TransitionsEMS

__version__ = "0.1.0"

__all__ = [
    "BHOG",
    "HOG",
    "BayesMultiOrderNetwork",
    "BayesianEmissionModel",
    "Constraint",
    "EmissionModel",
    "IncrementalHOGScorer",
    "MH_hog_detection",
    "MH_hog_detection_incremental",
    "MultiOrderNetwork",
    "NetworkConstraint",
    "NoConstraint",
    "Paths",
    "Transitions",
    "TransitionsEMS",
    "canonical_nodes",
    "exhaustive_hog_detection",
    "fit_bhog",
    "gibbs_hog_detection",
    "merge_split_hog_detection",
    "next_step_distribution",
    "opt_order_bayes_factors",
    "order_by_bayes_factor",
    "probability_of_orders",
]
