"""BHOG -- Bayesian detection of higher-order mesoscale structures in pathway data.

Core package implementing the method of "Bayesian Detection of Mesoscale
Structures in Pathway Data on Graphs": a generative model factorizing pathway
data into per-group node emissions and a multi-order (higher-order Markov)
model of group-to-group dynamics, with analytic Dirichlet-multinomial marginal
likelihoods, Bayes-factor order selection, and stochastic optimization over
the space of hard node partitions.

Typical usage
-------------
    from bhog import Paths, fit_bhog, next_step_distribution

    paths = Paths()
    for seq in sequences:                       # tuples of hashable node ids
        paths.add_path(tuple(seq))

    hog, node_to_group, order = fit_bhog(paths, max_order=3, max_n_groups=8)
    p = next_step_distribution(hog, history, node_to_index)

Lower-level control
-------------------
* `merge_split_hog_detection` / `gibbs_hog_detection` /
  `MH_hog_detection_incremental` (module `bhog.inference`): partition search on
  the fast incremental scorer (`IncrementalHOGScorer`) -- O(K*d_v) per move
  with exact undo; supports `NoConstraint` and `NetworkConstraint`.
* `bhog.hogdynamics`: the model classes (`BHOG`, `HOG`, emission models) and the
  reference implementation of the search (`MH_hog_detection`,
  `exhaustive_hog_detection`) that the fast scorer is verified against.
* `bhog.bmon`: the multi-order network model over an arbitrary state space
  (`BayesMultiOrderNetwork`) and Bayes-factor order selection
  (`opt_order_bayes_factors`).
* `bhog.constraint`: graph constraints restricting admissible transitions.
"""

from .paths import Paths, canonical_nodes
from .constraint import Constraint, NoConstraint, NetworkConstraint
from .transition_counts import Transitions, TransitionsEMS
from .bmon import (MultiOrderNetwork, BayesMultiOrderNetwork,
                   opt_order_bayes_factors, probability_of_orders)
from .hogdynamics import (EmissionModel, BayesianEmissionModel, HOG, BHOG,
                          exhaustive_hog_detection, MH_hog_detection)
from .inference import (IncrementalHOGScorer, MH_hog_detection_incremental,
                        gibbs_hog_detection, merge_split_hog_detection,
                        order_by_bayes_factor)
from .prediction import fit_bhog, infer_bhog, next_step_distribution

__version__ = "0.1.0"

__all__ = [
    "Paths", "canonical_nodes",
    "Constraint", "NoConstraint", "NetworkConstraint",
    "Transitions", "TransitionsEMS",
    "MultiOrderNetwork", "BayesMultiOrderNetwork",
    "opt_order_bayes_factors", "probability_of_orders",
    "EmissionModel", "BayesianEmissionModel", "HOG", "BHOG",
    "exhaustive_hog_detection", "MH_hog_detection",
    "IncrementalHOGScorer", "MH_hog_detection_incremental",
    "gibbs_hog_detection", "merge_split_hog_detection", "order_by_bayes_factor",
    "fit_bhog", "infer_bhog", "next_step_distribution",
    "__version__",
]
