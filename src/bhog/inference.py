"""
Incremental (delta-evaluation) MCMC for BHOG group detection.

The reference sampler `MH_hog_detection` (hogdynamics.py) recomputes the whole
BHOG marginal log-likelihood from scratch on every iteration: it relabels the
entire transition table into group space, rebuilds BHOG/Transitions/constraint
objects for every candidate order, and sums loggamma over every cell -- O(K * E)
per move (E = number of distinct (history, future) cells), even though a move
changes the group of a single node.

This module keeps that exact objective but evaluates each single-node move
incrementally:

  * Emission term  -- separable per group; a move v: a->b only touches groups
    a and b  => O(1).
  * Dynamics term  -- separable per group-history; a move only touches the
    group-cells of the node-level transitions in which v participates
    => O(K * d_v), d_v = #transitions touching v.

Per-history Dirichlet support
-----------------------------
Each history h contributes
    A(h) + loggamma(a0 * F_h) - loggamma(a0 * F_h + N_h)
with A(h) the F-independent part and F_h = |future_of(h)| the support size.

  * NoConstraint:    future_of(h) = all occupied groups  => F_h = B_occ for every
    history.  A single global support; the two F-dependent terms are refreshed
    (from a count histogram) only when a move empties / fills a group.

  * NetworkConstraint: future_of(()) = all occupied groups (B_occ), but for
    |h| >= 1, future_of(h) = successors of h's last group in the *quotient*
    graph.  So F_h = D[g_last], the out-degree of the history's last group.
    We maintain the quotient graph's edge multiplicities and per-group
    out-degrees D[p] incrementally, bucket each history's contribution by its
    last group p, and recompute only the buckets whose counts or whose D[p]
    changed.

Both modes replicate opt_order_likelihood() exactly: for a model of order k,
    LH(k) = sum_{i<k} L_start_i + L_stat_k + L_emit
and the score returned is max_k LH(k) with argmax k.

Rejected proposals are reverted in O(touched) via an exact undo log.
"""

import numpy as _np
from collections import defaultdict as _defaultdict
from collections import Counter as _Counter
from scipy.special import loggamma as _loggamma

from .transition_counts import TransitionsEMS as _TransitionsEMS
from .constraint import NoConstraint as _NoConstraint
from .constraint import NetworkConstraint as _NetworkConstraint
from .paths import canonical_nodes as _canonical_nodes

try:
    from tqdm import tqdm as _tqdm
except Exception:  # pragma: no cover
    def _tqdm(x, **k):
        return x


class IncrementalHOGScorer(object):
    """Maintains the BHOG marginal log-likelihood under single-node moves.

    Tables are indexed by key = (table, order) with table 0 = "start"
    (path-beginning transitions, orders 0..K-1) and table 1 = "stationary"
    (bulk transitions, orders 0..K), mirroring TransitionsEMS.
    """

    def __init__(self, paths, nodes, max_order, node_to_group,
                 group_alpha_0=1.0, emissions_alpha_0=1.0, constraint=None,
                 partition_prior=False, emission_weight=1.0,
                 emission_model='dirichlet', emission_c=1.0,
                 emission_base='empirical'):
        if constraint is None or isinstance(constraint, _NoConstraint):
            self.mode = 'none'
        elif isinstance(constraint, _NetworkConstraint):
            self.mode = 'network'
        else:
            raise TypeError("constraint must be None, NoConstraint or NetworkConstraint")

        self.K = int(max_order)
        self.ag = float(group_alpha_0)        # dynamics (group transition) prior
        self.ae = float(emissions_alpha_0)    # emission prior
        self.nodes = list(nodes)
        self.g = dict(node_to_group)          # node -> group (mutated in place)

        # optional nonparametric prior over the partition (see _log_pz): it makes
        # the objective select the number of groups instead of running to the max.
        self.partition_prior = partition_prior
        # emission_weight beta tempers the emission term's influence on the
        # objective: score uses beta * L_emit. The emission contributes per token
        # (~T) while the partition lives at the per-node scale (~N), so emission
        # over-counts node identity and drives over-splitting; beta < 1 (e.g. ~N/T,
        # a coarsened / power-likelihood; Miller & Dunson 2019) rebalances it.
        self.emission_weight = float(emission_weight)
        self.N = len(self.nodes)
        self._logN = _np.log(self.N)
        self._lgN = float(_loggamma(self.N))
        self._lgN1 = float(_loggamma(self.N + 1))
        self._lgfact_cache = {0: 0.0, 1: 0.0}   # n -> loggamma(n+1) = log(n!)

        # table/order keys
        self._all_keys = [(0, i) for i in range(self.K)] + \
                         [(1, i) for i in range(self.K + 1)]
        self._keys_ge1 = [(0, i) for i in range(1, self.K)] + \
                         [(1, i) for i in range(1, self.K + 1)]

        # --- node-space evidence, built once ---
        ems = _TransitionsEMS(max_order=self.K)   # no safety constraint => faster
        ems.add_paths(paths)

        # emission counts x_n = total occurrences of node n (stationary order-0)
        c0 = ems._stationary_transitions[0][tuple()]
        self.x_node = {n: c0.get(n, 0) for n in self.nodes}
        self.c_node = {n: _loggamma(self.ae + self.x_node[n]) for n in self.nodes}

        # hierarchical / shared-base emission: groups draw emissions from a global
        # base measure phi over ALL nodes with concentration c, so a singleton is
        # charged for node identity (not a free perfect predictor). Partition-
        # dependent part is const - sum_g loggamma(c + X_g) + B*loggamma(c).
        #
        # WARNING -- not the paper's model, and not a proper marginal likelihood.
        # With open support, sum_{v in g} pi_{v|g} < 1, so the per-step probability
        # sum_v pi_{v|gamma(v)} pi_{gamma(v)|hist} < 1: the path "likelihood" is
        # sub-normalized (deficient). It equals p(paths AND every emission lands in
        # its own group), not p(paths). Use only as a granularity REGULARIZER for
        # exploratory runs; all paper experiments must use the default 'dirichlet'
        # emission, which is the exact (verified) objective of hogdynamics.py.
        self.emission_model = emission_model
        if emission_model == 'hierarchical':
            self.emission_c = float(emission_c)
            T = sum(self.x_node.values())
            if emission_base == 'uniform':
                phi = {n: 1.0 / self.N for n in self.nodes}
            else:                                   # 'empirical' base ~ node freq
                phi = {n: self.x_node[n] / T for n in self.nodes}
            an = {n: self.emission_c * phi[n] for n in self.nodes}
            self._lg_c = float(_loggamma(self.emission_c))
            self._hier_const = sum(
                float(_loggamma(an[n] + self.x_node[n])) - float(_loggamma(an[n]))
                for n in self.nodes)
            self._lg_cX_cache = {}                   # X -> loggamma(c + X)

        # node-space transition items per table/order: (history, future, count)
        self.start_items = {i: [] for i in range(self.K)}
        self.stat_items = {i: [] for i in range(self.K + 1)}
        for i in range(self.K):
            for h, ctr in ems._start_transitions[i].items():
                for f, c in ctr.items():
                    self.start_items[i].append((h, f, c))
        for i in range(self.K + 1):
            for h, ctr in ems._stationary_transitions[i].items():
                for f, c in ctr.items():
                    self.stat_items[i].append((h, f, c))

        # index: node v -> records (table, order, history, future, count, vpos, f_is_v)
        # vpos = positions of v in the history; f_is_v = (future is v). These let a
        # move build the new group-image by swapping v's slots in the old image,
        # so move_and_score needs only a single pass over the records.
        self.participates = _defaultdict(list)
        for table, items, n_orders in ((0, self.start_items, self.K),
                                       (1, self.stat_items, self.K + 1)):
            for i in range(n_orders):
                for (h, f, c) in items[i]:
                    for v in set(h) | {f}:
                        vpos = tuple(idx for idx, n in enumerate(h) if n == v)
                        self.participates[v].append((table, i, h, f, c, vpos, f == v))

        # quotient-graph inputs (network mode only); incident records carry
        # (s, t, s_is_v, t_is_v) so edge images swap v's endpoint to b in one pass.
        if self.mode == 'network':
            self.node_edges = list(constraint._edges)
            self.incident = _defaultdict(list)
            for (s, t) in self.node_edges:
                self.incident[s].append((s, t, True, t == s))
                if t != s:
                    self.incident[t].append((s, t, False, True))

        # loggamma caches
        self._lg_ag_cache = {}          # x -> loggamma(ag + x)
        self._lg_agF_cache = {}         # (F, N) -> loggamma(ag*F + N)
        self.lg_ag0 = _loggamma(self.ag)
        self.lg_ae0 = _loggamma(self.ae)

        self._undo = None
        self._init_tables()

    # ---- cached loggamma helpers -------------------------------------------
    def _lgag(self, x):
        v = self._lg_ag_cache.get(x)
        if v is None:
            v = float(_loggamma(self.ag + x))
            self._lg_ag_cache[x] = v
        return v

    def _lgagF(self, F, N):
        key = (F, N)
        v = self._lg_agF_cache.get(key)
        if v is None:
            v = float(_loggamma(self.ag * F + N))
            self._lg_agF_cache[key] = v
        return v

    def _lg_fact(self, n):
        v = self._lgfact_cache.get(n)
        if v is None:
            v = float(_loggamma(n + 1))
            self._lgfact_cache[n] = v
        return v

    def _log_pz(self):
        """log P(partition) under the nonparametric microcanonical-SBM prior
        (Peixoto): P(B)=1/N, P(sizes|B)=1/C(N-1,B-1), P(labels|sizes)=prod n_r!/N!.
        Adds a description-length penalty that grows with the number of groups B,
        so the marginal likelihood no longer runs to the finest partition."""
        B = self.F
        N = self.N
        sum_lg = 0.0
        for n in self.group_size.values():
            if n > 0:
                sum_lg += self._lg_fact(n)
        # S = -log P(z) = log N + log C(N-1,B-1) + log(N!/prod n_r!)
        S = (self._logN
             + (self._lgN - self._lg_fact(B - 1) - float(_loggamma(N - B + 1)))
             + (self._lgN1 - sum_lg))
        return -S

    def _lg_cX(self, X):
        v = self._lg_cX_cache.get(X)
        if v is None:
            v = float(_loggamma(self.emission_c + X))
            self._lg_cX_cache[X] = v
        return v

    def _emission_term(self):
        """Emission contribution to the objective (times emission_weight).
        'dirichlet' = the standard per-group Dirichlet-multinomial (self.L_emit).
        'hierarchical' = shared global base over all nodes (option 4c)."""
        if self.emission_model == 'dirichlet':
            return self.emission_weight * self.L_emit
        s = 0.0                                     # hierarchical
        for grp, sz in self.group_size.items():
            if sz > 0:
                s += self._lg_cX(self.group_X[grp])
        L = self._hier_const - s + self.F * self._lg_c
        return self.emission_weight * L

    # ---- emission per-group term -------------------------------------------
    def _eterm(self, grp):
        s = self.group_size.get(grp, 0)
        if s == 0:
            return 0.0
        X = self.group_X[grp]
        S = self.group_S[grp]
        return S - float(_loggamma(self.ae * s + X)) - s * self.lg_ae0 \
            + float(_loggamma(self.ae * s))

    # ---- support size for a bucket -----------------------------------------
    def _Fval(self, p):
        """support size F for a bucket keyed by last-group p (None => order 0)."""
        return self.F if p is None else self.D.get(p, 0)

    def _bucket_c(self, p, M, H):
        """F-dependent contribution of a bucket: M*lg(a0 F) - sum_N H[N] lg(a0 F + N).

        An empty bucket (M == 0) contributes 0. This guard matters when a group
        is emptied: its out-degree D[p] drops to 0, so lg(a0*D[p]) = lg(0) = +inf,
        and the M*lg(a0 F) term would otherwise evaluate 0*inf = NaN.
        """
        if M == 0:
            return 0.0
        F = self._Fval(p)
        s = 0.0
        for N, cnt in H.items():
            s += cnt * self._lgagF(F, N)
        return M * self._lgagF(F, 0) - s

    # ---- full (re)build of all running aggregates --------------------------
    def _init_tables(self):
        g = self.g
        # emission aggregates + occupied-group count F (= B_occ)
        self.group_size = _defaultdict(int)
        self.group_X = _defaultdict(int)
        self.group_S = _defaultdict(float)
        for n in self.nodes:
            gg = g[n]
            self.group_size[gg] += 1
            self.group_X[gg] += self.x_node[n]
            self.group_S[gg] += self.c_node[n]
        self.F = sum(1 for s in self.group_size.values() if s > 0)
        self.L_emit = sum(self._eterm(gg) for gg in list(self.group_size))

        # dynamics group-space cells + per-history totals
        self.cells = {key: _defaultdict(int) for key in self._all_keys}
        self.Nh = {key: _defaultdict(int) for key in self._all_keys}
        for i in range(self.K):
            cells, Nh = self.cells[(0, i)], self.Nh[(0, i)]
            for (h, f, c) in self.start_items[i]:
                gh = tuple(g[n] for n in h)
                cells[(gh, g[f])] += c
                Nh[gh] += c
        for i in range(self.K + 1):
            cells, Nh = self.cells[(1, i)], self.Nh[(1, i)]
            for (h, f, c) in self.stat_items[i]:
                gh = tuple(g[n] for n in h)
                cells[(gh, g[f])] += c
                Nh[gh] += c

        # F-independent part A[key] = sum_cells [lg(ag+x) - lg(ag)]
        self.A = {}
        for key in self._all_keys:
            A = 0.0
            for x in self.cells[key].values():
                A += self._lgag(x) - self.lg_ag0
            self.A[key] = A

        if self.mode == 'none':
            self._init_none()
        else:
            self._init_network()

    def _init_none(self):
        # one global histogram per table/order (F = B_occ for all histories)
        self.M = {}
        self.SlogG = {}
        self.Hhist = {}
        F = self.F
        for key in self._all_keys:
            M = 0
            Hh = _defaultdict(int)
            Slog = 0.0
            for N in self.Nh[key].values():
                if N > 0:
                    M += 1
                    Hh[N] += 1
                    Slog += self._lgagF(F, N)
            self.M[key] = M
            self.Hhist[key] = Hh
            self.SlogG[key] = Slog

    def _init_network(self):
        # quotient graph: edge multiplicities + out-degrees
        g = self.g
        self.Egroup = {}
        self.D = _defaultdict(int)
        for (s, t) in self.node_edges:
            pair = (g[s], g[t])
            if self.Egroup.get(pair, 0) == 0:
                self.D[pair[0]] += 1
            self.Egroup[pair] = self.Egroup.get(pair, 0) + 1

        # buckets[key][p] = [M, Counter(N->count), c]; p = None for order 0
        self.buckets = {key: {} for key in self._all_keys}
        self.C_running = {key: 0.0 for key in self._all_keys}
        for key in self._all_keys:
            table, order = key
            bdict = self.buckets[key]
            for gh, N in self.Nh[key].items():
                if N <= 0:
                    continue
                p = None if order == 0 else gh[-1]
                b = bdict.get(p)
                if b is None:
                    b = [0, _Counter(), 0.0]
                    bdict[p] = b
                b[0] += 1
                b[1][N] += 1
            csum = 0.0
            for p, b in bdict.items():
                b[2] = self._bucket_c(p, b[0], b[1])
                csum += b[2]
            self.C_running[key] = csum

    # ---- scoring -----------------------------------------------------------
    def score(self):
        """Return (opt_order, objective) for the current grouping. The objective
        is max_k LH(k) (marginal loglh), plus log P(partition) if partition_prior
        is on (a B-independent shift per k, so it never changes the argmax k)."""
        best = -_np.inf
        best_k = 0
        prefix = 0.0
        lem = self._emission_term()
        if self.mode == 'none':
            lgF = self._lgagF(self.F, 0)
            for k in range(self.K + 1):
                L_stat_k = self.A[(1, k)] + self.M[(1, k)] * lgF - self.SlogG[(1, k)]
                lh = prefix + L_stat_k + lem
                if lh > best:
                    best, best_k = lh, k
                if k < self.K:
                    sk = (0, k)
                    prefix += self.A[sk] + self.M[sk] * lgF - self.SlogG[sk]
        else:
            for k in range(self.K + 1):
                L_stat_k = self.A[(1, k)] + self.C_running[(1, k)]
                lh = prefix + L_stat_k + lem
                if lh > best:
                    best, best_k = lh, k
                if k < self.K:
                    sk = (0, k)
                    prefix += self.A[sk] + self.C_running[sk]
        if self.partition_prior:
            best += self._log_pz()
        return best_k, float(best)

    def per_order_loglh(self):
        """Return [LH(0), ..., LH(K)] -- the marginal loglh of the model of each
        max-order k for the current partition (LH(k) = sum_{i<k} L_start_i +
        L_stat_k + L_emit). score() returns (argmax_k, max_k); this exposes the
        full vector so the order can instead be chosen by the paper's Bayes-factor
        rule (see order_by_bayes_factor). The partition prior is a k-independent
        shift and is intentionally omitted (it cancels in any order comparison)."""
        lem = self._emission_term()
        out = []
        prefix = 0.0
        if self.mode == 'none':
            lgF = self._lgagF(self.F, 0)
            for k in range(self.K + 1):
                out.append(prefix + self.A[(1, k)] + self.M[(1, k)] * lgF
                           - self.SlogG[(1, k)] + lem)
                if k < self.K:
                    prefix += (self.A[(0, k)] + self.M[(0, k)] * lgF
                               - self.SlogG[(0, k)])
        else:
            for k in range(self.K + 1):
                out.append(prefix + self.A[(1, k)] + self.C_running[(1, k)] + lem)
                if k < self.K:
                    prefix += self.A[(0, k)] + self.C_running[(0, k)]
        return [float(x) for x in out]

    # ---- single-node move with exact undo ----------------------------------
    def move_and_score(self, v, b):
        """Move node v to group b, update all aggregates, return (opt_order, loglh)."""
        a = self.g[v]
        assert a != b, "move target must differ from current group"
        F = self.F
        undo = {'v': v, 'a': a, 'F': F, 'L_emit': self.L_emit,
                'A': {}, 'cells': [], 'Nh': [], 'emit': {}}
        self._undo = undo

        def snapA(key):
            if key not in undo['A']:
                undo['A'][key] = self.A[key]

        # (1) net group-cell deltas from the transitions touching v, in a single
        #     pass: the old image uses g (with v in a); the new image is the old
        #     one with v's slots swapped to b (no second remap).
        g = self.g
        items = self.participates[v]
        cell_delta = _defaultdict(int)
        for (table, order, h, f, c, vpos, fisv) in items:
            gh = tuple(g[n] for n in h)
            gf = g[f]
            cell_delta[(table, order, gh, gf)] -= c
            if vpos:
                ghl = list(gh)
                for i in vpos:
                    ghl[i] = b
                gh = tuple(ghl)
            cell_delta[(table, order, gh, b if fisv else gf)] += c
        if self.mode == 'network':
            edge_delta = _defaultdict(int)
            for (s, t, siv, tiv) in self.incident[v]:
                so, to = g[s], g[t]
                edge_delta[(so, to)] -= 1
                edge_delta[(b if siv else so, b if tiv else to)] += 1
        self.g[v] = b

        # (2) apply cell deltas -> A, and accumulate per-history N deltas
        hist_delta = _defaultdict(int)
        for (table, order, gh, gf), d in cell_delta.items():
            if d == 0:
                continue
            key = (table, order)
            snapA(key)
            cells = self.cells[key]
            x_old = cells.get((gh, gf), 0)
            x_new = x_old + d
            undo['cells'].append((key, (gh, gf), x_old))
            if x_new == 0:
                cells.pop((gh, gf), None)
            else:
                cells[(gh, gf)] = x_new
            self.A[key] += self._lgag(x_new) - self._lgag(x_old)
            hist_delta[(key, gh)] += d

        if self.mode == 'none':
            self._move_none(hist_delta, undo, F, a, b)
        else:
            self._move_network(hist_delta, edge_delta, undo, a, b)

        return self.score()

    # ---- NoConstraint move (single global support F = B_occ) ---------------
    def _move_none(self, hist_delta, undo, F, a, b):
        undo['MS'] = {}
        undo['Hhist'] = []

        def snapMS(key):
            if key not in undo['MS']:
                undo['MS'][key] = (self.M[key], self.SlogG[key])

        for (key, gh), dN in hist_delta.items():
            if dN == 0:
                continue
            snapMS(key)
            Nh = self.Nh[key]
            Hh = self.Hhist[key]
            N_old = Nh.get(gh, 0)
            N_new = N_old + dN
            undo['Nh'].append((key, gh, N_old))
            if N_new == 0:
                Nh.pop(gh, None)
            else:
                Nh[gh] = N_new
            self.M[key] += (1 if N_new > 0 else 0) - (1 if N_old > 0 else 0)
            if N_old > 0:
                undo['Hhist'].append((key, N_old, Hh[N_old]))
                Hh[N_old] -= 1
                if Hh[N_old] == 0:
                    del Hh[N_old]
            if N_new > 0:
                undo['Hhist'].append((key, N_new, Hh.get(N_new, 0)))
                Hh[N_new] = Hh.get(N_new, 0) + 1
            self.SlogG[key] += (self._lgagF(F, N_new) if N_new > 0 else 0.0) \
                - (self._lgagF(F, N_old) if N_old > 0 else 0.0)

        # emission + occupied-group count
        newF = self._update_emission(undo, a, b)
        if newF != F:
            for key in self.SlogG:
                snapMS(key)
                Hh = self.Hhist[key]
                self.SlogG[key] = sum(cnt * self._lgagF(newF, N)
                                      for N, cnt in Hh.items())
        self.F = newF

    # ---- NetworkConstraint move (per-last-group support D[p]) --------------
    def _move_network(self, hist_delta, edge_delta, undo, a, b):
        undo['buckets'] = {}
        undo['bucket_created'] = set()
        undo['C_running'] = {}
        undo['Egroup'] = []
        undo['D'] = {}
        dirty = set()

        def bsnap(bk3):
            if bk3 in undo['bucket_created'] or bk3 in undo['buckets']:
                return
            table, order, p = bk3
            bk = self.buckets[(table, order)][p]
            undo['buckets'][bk3] = (bk[0], dict(bk[1]), bk[2])

        def dsnap(p):
            if p not in undo['D']:
                undo['D'][p] = self.D[p]

        # (a) per-history count updates -> Nh + bucket M / histogram
        for (key, gh), dN in hist_delta.items():
            if dN == 0:
                continue
            table, order = key
            Nh = self.Nh[key]
            N_old = Nh.get(gh, 0)
            N_new = N_old + dN
            undo['Nh'].append((key, gh, N_old))
            if N_new == 0:
                Nh.pop(gh, None)
            else:
                Nh[gh] = N_new
            p = None if order == 0 else gh[-1]
            bk3 = (table, order, p)
            bdict = self.buckets[key]
            if p not in bdict:
                bdict[p] = [0, _Counter(), 0.0]
                undo['bucket_created'].add(bk3)
            else:
                bsnap(bk3)
            bk = bdict[p]
            if N_old > 0:
                bk[1][N_old] -= 1
                if bk[1][N_old] == 0:
                    del bk[1][N_old]
            if N_new > 0:
                bk[1][N_new] += 1
            bk[0] += (1 if N_new > 0 else 0) - (1 if N_old > 0 else 0)
            dirty.add(bk3)

        # (b) quotient-graph edge updates -> Egroup, D
        changedD = set()
        for pair, d in edge_delta.items():
            if d == 0:
                continue
            old = self.Egroup.get(pair, 0)
            new = old + d
            undo['Egroup'].append((pair, old))
            p = pair[0]
            if old == 0 and new > 0:
                dsnap(p)
                self.D[p] += 1
                changedD.add(p)
            elif old > 0 and new == 0:
                dsnap(p)
                self.D[p] -= 1
                changedD.add(p)
            if new == 0:
                self.Egroup.pop(pair, None)
            else:
                self.Egroup[pair] = new
        for p in changedD:
            for key in self._keys_ge1:
                if p in self.buckets[key]:
                    bk3 = (key[0], key[1], p)
                    bsnap(bk3)
                    dirty.add(bk3)

        # (c) emission + occupied-group count; B_occ change touches order-0 buckets
        newF = self._update_emission(undo, a, b)
        if newF != self.F:
            for table in (0, 1):
                key = (table, 0)
                if None in self.buckets[key]:
                    bk3 = (table, 0, None)
                    bsnap(bk3)
                    dirty.add(bk3)
        self.F = newF

        # (d) recompute dirty buckets, update C_running
        dC = _defaultdict(float)
        for (table, order, p) in dirty:
            key = (table, order)
            bk = self.buckets[key].get(p)
            if bk is None:
                continue
            new_c = self._bucket_c(p, bk[0], bk[1])
            dC[key] += new_c - bk[2]
            bk[2] = new_c
        for key, dval in dC.items():
            if key not in undo['C_running']:
                undo['C_running'][key] = self.C_running[key]
            self.C_running[key] += dval

    # ---- emission update shared by both modes ------------------------------
    def _update_emission(self, undo, a, b):
        xv, cv = self.x_node[undo['v']], self.c_node[undo['v']]
        size_b_old = self.group_size.get(b, 0)
        undo['emit'][a] = (self.group_size[a], self.group_X[a], self.group_S[a])
        undo['emit'][b] = (size_b_old, self.group_X.get(b, 0), self.group_S.get(b, 0))
        old_e = self._eterm(a) + self._eterm(b)
        self.group_size[a] -= 1
        self.group_X[a] -= xv
        self.group_S[a] -= cv
        self.group_size[b] = size_b_old + 1
        self.group_X[b] = self.group_X.get(b, 0) + xv
        self.group_S[b] = self.group_S.get(b, 0) + cv
        a_emptied = (self.group_size[a] == 0)
        self.L_emit += (self._eterm(a) + self._eterm(b)) - old_e
        return self.F + (1 if size_b_old == 0 else 0) - (1 if a_emptied else 0)

    # ---- exact undo --------------------------------------------------------
    def _revert(self, u):
        """Revert one move's undo log (exact). See undo() / revert_moves()."""
        for key, A in u['A'].items():
            self.A[key] = A
        for key, cell, x_old in reversed(u['cells']):
            cells = self.cells[key]
            if x_old == 0:
                cells.pop(cell, None)
            else:
                cells[cell] = x_old
        for key, gh, N_old in reversed(u['Nh']):
            Nh = self.Nh[key]
            if N_old == 0:
                Nh.pop(gh, None)
            else:
                Nh[gh] = N_old

        if self.mode == 'none':
            for key, (M, S) in u['MS'].items():
                self.M[key] = M
                self.SlogG[key] = S
            for key, N, val in reversed(u['Hhist']):
                Hh = self.Hhist[key]
                if val == 0:
                    Hh.pop(N, None)
                else:
                    Hh[N] = val
        else:
            for (table, order, p), (M, H, c) in u['buckets'].items():
                self.buckets[(table, order)][p] = [M, _Counter(H), c]
            for (table, order, p) in u['bucket_created']:
                self.buckets[(table, order)].pop(p, None)
            for key, val in u['C_running'].items():
                self.C_running[key] = val
            for pair, old in reversed(u['Egroup']):
                if old == 0:
                    self.Egroup.pop(pair, None)
                else:
                    self.Egroup[pair] = old
            for p, old in u['D'].items():
                self.D[p] = old

        for grp, (sz, X, S) in u['emit'].items():
            self.group_size[grp] = sz
            self.group_X[grp] = X
            self.group_S[grp] = S
        self.L_emit = u['L_emit']
        self.F = u['F']
        self.g[u['v']] = u['a']

    def undo(self):
        """Revert the last single move_and_score()."""
        self._revert(self._undo)
        self._undo = None

    # ---- compound (multi-node) moves: merge / split ------------------------
    def apply_moves(self, moves):
        """Apply a list of (node, target_group) moves in order (skipping no-ops).
        Returns (opt_k, loglh, logs); pass `logs` to revert_moves() to roll the
        whole sequence back exactly."""
        logs = []
        k, L = self.score()
        for v, b in moves:
            if self.g[v] == b:
                continue
            k, L = self.move_and_score(v, b)
            logs.append(self._undo)
        return k, L, logs

    def revert_moves(self, logs):
        """Exactly undo a sequence applied via apply_moves / captured logs."""
        for u in reversed(logs):
            self._revert(u)

    def conditional_scores_subset(self, v, groups):
        """Like conditional_scores but only over the given candidate groups;
        returns a list of (opt_k, loglh) aligned with `groups`. State unchanged."""
        a = self.g[v]
        cur_k, cur_L = self.score()
        out = []
        for b in groups:
            if b == a:
                out.append((cur_k, cur_L))
            else:
                k, L = self.move_and_score(v, b)
                self.undo()
                out.append((k, L))
        return out

    # ---- collapsed-Gibbs conditional ---------------------------------------
    def conditional_scores(self, v, n_groups):
        """Marginal loglh (and opt order) for assigning node v to each group
        0..n_groups-1, all other assignments fixed; leaves state unchanged.

        Each candidate is one O(K*d_v) delta (move_and_score) immediately undone,
        reusing v's transition/edge neighbourhood -- so the whole conditional
        costs O(n_groups * K * d_v).
        """
        a = self.g[v]
        cur_k, cur_L = self.score()
        loglh = _np.empty(n_groups)
        opt_k = _np.empty(n_groups, dtype=_np.int64)
        for b in range(n_groups):
            if b == a:
                loglh[b] = cur_L
                opt_k[b] = cur_k
            else:
                kb, Lb = self.move_and_score(v, b)
                loglh[b] = Lb
                opt_k[b] = kb
                self.undo()
        return loglh, opt_k


def MH_hog_detection_incremental(
        paths,
        constraint,
        max_order,
        max_n_groups,
        start_node_to_group=None,
        n_iter=10_000,
        eps=150,
        group_alpha_0=1,
        emissions_alpha_0=1,
        partition_prior=False,
        emission_weight=1.0,
        emission_model='dirichlet',
        emission_c=1.0,
        progress=True,
        trace_every=None,
        trace=None,
):
    """Drop-in incremental replacement for hogdynamics.MH_hog_detection.

    Mirrors the reference sampler's RNG usage and accept/reject logic exactly,
    so that with the same numpy seed it produces the same chain -- but evaluates
    each proposal incrementally instead of recomputing from scratch.
    Supports constraint=None / NoConstraint / NetworkConstraint.
    Returns (opt_k_best, node_to_group_best, loglh_list).

    `trace_every=m` appends {'iter', 'loglh', 'partition'} snapshots of the
    CURRENT state every m iterations (plus iteration 0) to the list `trace`,
    which is created if not given and, when requested, returned as a fourth
    element. Use this instead of restarting the sampler in chunks: each call
    rebuilds the scorer from the paths, so chunking a run into k pieces pays
    that O(E*K) setup k times over.
    """
    nodes = _canonical_nodes(paths._nodes)
    if constraint is None:
        constraint = _NoConstraint(nodes)
    assert isinstance(constraint, (_NoConstraint, _NetworkConstraint)), \
        "constraint must be None, NoConstraint or NetworkConstraint."

    if start_node_to_group is None:
        node_to_group_current = {n: _np.random.randint(max_n_groups) for n in nodes}
    else:
        node_to_group_current = dict(start_node_to_group)

    scorer = IncrementalHOGScorer(
        paths, nodes, max_order, node_to_group_current,
        group_alpha_0=group_alpha_0, emissions_alpha_0=emissions_alpha_0,
        constraint=constraint, partition_prior=partition_prior,
        emission_weight=emission_weight, emission_model=emission_model,
        emission_c=emission_c)

    opt_k_current, loglh_current = scorer.score()
    loglh_best = loglh_current
    opt_k_best = opt_k_current
    node_to_group_best = dict(scorer.g)
    loglh_list = [loglh_current]
    if trace_every:
        if trace is None:
            trace = []
        trace.append({"iter": 0, "loglh": float(loglh_current),
                      "partition": dict(scorer.g)})

    iterator = _tqdm(range(n_iter)) if progress else range(n_iter)
    for _step in iterator:
        change_node = _np.random.choice(nodes)
        change_to_group = _np.random.randint(max_n_groups)
        while change_to_group == scorer.g[change_node]:
            change_to_group = _np.random.randint(max_n_groups)

        opt_k_next, loglh_next = scorer.move_and_score(change_node, change_to_group)

        accept = False
        if loglh_next - loglh_current >= 0:
            accept = True
            if loglh_next - loglh_best >= 0:
                loglh_best = loglh_next
                opt_k_best = opt_k_next
                node_to_group_best = dict(scorer.g)
        elif _np.random.sample() < _np.exp(loglh_next - loglh_current):
            accept = True

        if accept:
            opt_k_current = opt_k_next
            loglh_current = loglh_next
        else:
            scorer.undo()
        loglh_list.append(loglh_current)
        if trace_every and (_step + 1) % trace_every == 0:
            trace.append({"iter": _step + 1, "loglh": float(loglh_current),
                          "partition": dict(scorer.g)})

    if trace_every:
        return opt_k_best, node_to_group_best, loglh_list, trace
    return opt_k_best, node_to_group_best, loglh_list


def gibbs_hog_detection(
        paths,
        constraint,
        max_order,
        max_n_groups,
        start_node_to_group=None,
        n_sweeps=20,
        temperature=1.0,
        group_alpha_0=1,
        emissions_alpha_0=1,
        partition_prior=False,
        emission_weight=1.0,
        emission_model='dirichlet',
        emission_c=1.0,
        progress=True,
):
    """Collapsed-Gibbs group detection.

    Each sweep visits every node once (random order); for the visited node it
    scores assigning it to *every* group (collapsed marginal likelihood, the same
    max_k LH(k) objective the other samplers optimise), forms a categorical from
    the softmax of those scores, and samples the node's group -- no accept/reject.

    `temperature` controls exploration vs optimisation:
      * a float < 1 sharpens toward greedy / coordinate-ascent; T = 1 is the
        Gibbs sampler of exp(profile-loglh);
      * a (T_start, T_end) tuple anneals geometrically across sweeps -- explore
        hot, then settle into a good optimum -- which escapes the local optima
        that fixed-T Gibbs and greedy MH get stuck in.
    Supports NoConstraint / NetworkConstraint. Returns
    (opt_k_best, node_to_group_best, loglh_list) (one entry per node update).
    """
    nodes = _canonical_nodes(paths._nodes)
    if constraint is None:
        constraint = _NoConstraint(nodes)
    assert isinstance(constraint, (_NoConstraint, _NetworkConstraint)), \
        "constraint must be None, NoConstraint or NetworkConstraint."

    if start_node_to_group is None:
        node_to_group_current = {n: _np.random.randint(max_n_groups) for n in nodes}
    else:
        node_to_group_current = dict(start_node_to_group)

    scorer = IncrementalHOGScorer(
        paths, nodes, max_order, node_to_group_current,
        group_alpha_0=group_alpha_0, emissions_alpha_0=emissions_alpha_0,
        constraint=constraint, partition_prior=partition_prior,
        emission_weight=emission_weight, emission_model=emission_model,
        emission_c=emission_c)

    # temperature schedule per sweep (geometric if a (start, end) pair is given)
    if isinstance(temperature, (tuple, list)):
        t0, t1 = float(temperature[0]), float(temperature[1])
        if n_sweeps > 1:
            schedule = [t0 * (t1 / t0) ** (s / (n_sweeps - 1)) for s in range(n_sweeps)]
        else:
            schedule = [t1]
    else:
        schedule = [float(temperature)] * n_sweeps

    opt_k_current, loglh_current = scorer.score()
    loglh_best = loglh_current
    opt_k_best = opt_k_current
    node_to_group_best = dict(scorer.g)
    loglh_list = [loglh_current]

    sweeps = _tqdm(range(n_sweeps)) if progress else range(n_sweeps)
    for sweep in sweeps:
        T = schedule[sweep]
        order = list(nodes)
        _np.random.shuffle(order)
        for v in order:
            loglh, opt_k = scorer.conditional_scores(v, max_n_groups)
            w = _np.exp((loglh - loglh.max()) / T)
            w /= w.sum()
            b_star = int(_np.random.choice(max_n_groups, p=w))
            if b_star != scorer.g[v]:
                opt_k_current, loglh_current = scorer.move_and_score(v, b_star)
            else:
                loglh_current = float(loglh[b_star])
                opt_k_current = int(opt_k[b_star])
            if loglh_current > loglh_best:
                loglh_best = loglh_current
                opt_k_best = opt_k_current
                node_to_group_best = dict(scorer.g)
            loglh_list.append(loglh_current)

    return opt_k_best, node_to_group_best, loglh_list


# ============================================================================
#  Merge-split moves: large coordinated changes for better optima
# ============================================================================
#
#  Single-node moves (MH / Gibbs) get trapped in local optima: to merge two
#  groups that should be one, or split one that should be two, they must pass
#  through many low-probability intermediate partitions. Merge-split makes those
#  changes in one coordinated proposal:
#
#    * merge(s -> r): move every node of group s into group r.
#    * split(r -> r, r'): partition r's nodes into two groups, where the
#      bipartition is *proposed* by a short restricted Gibbs over r's nodes
#      constrained to the two labels (so it is a sensible split, not random).
#
#  At BHOG's loglh scale (deltas of hundreds of nats) temperature-based
#  acceptance is effectively greedy, so the gain comes from better *proposals*,
#  accepted greedily. Compound moves are rolled back exactly on rejection via
#  apply_moves/revert_moves (the per-move undo logs reverted in reverse).


def _occupied_groups(scorer):
    return [grp for grp, s in scorer.group_size.items() if s > 0]


def _free_group_label(scorer, max_n_groups):
    for grp in range(max_n_groups):
        if scorer.group_size.get(grp, 0) == 0:
            return grp
    return None


def _restricted_split(scorer, r, rp, inner_sweeps, inner_T, rng):
    """Propose a split of group r into (r, rp) via a short restricted Gibbs over
    r's nodes constrained to the two labels. Applies the moves; returns
    (logs, opt_k, loglh). Keep with nothing / roll back with revert_moves(logs)."""
    nodes_r = [v for v in scorer.nodes if scorer.g[v] == r]
    logs = []
    if len(nodes_r) < 2:
        k, L = scorer.score()
        return logs, k, L
    # seed: send a random ~half of the nodes to the new label
    for v in nodes_r:
        if rng.random() < 0.5:
            scorer.move_and_score(v, rp)
            logs.append(scorer._undo)
    cands = (r, rp)
    for _ in range(inner_sweeps):
        rng.shuffle(nodes_r)
        for v in nodes_r:
            sc = scorer.conditional_scores_subset(v, cands)
            L0, L1 = sc[0][1], sc[1][1]
            m = L0 if L0 > L1 else L1
            w0 = _np.exp((L0 - m) / inner_T)
            w1 = _np.exp((L1 - m) / inner_T)
            b = r if rng.random() < w0 / (w0 + w1) else rp
            if b != scorer.g[v]:
                scorer.move_and_score(v, b)
                logs.append(scorer._undo)
    k, L = scorer.score()
    return logs, k, L


def _split_global_refine(scorer, r, rp, inner_sweeps, inner_T, rng, max_n_groups):
    """Split-then-global-refine: seed a bipartition of group r into (r, rp) to
    give the new label a critical mass, then refine those nodes over *all* groups
    (full conditional) -- so a node freed from r can also land in a third existing
    group, not only r or rp. Applies the moves; returns (logs, opt_k, loglh)."""
    nodes_r = [v for v in scorer.nodes if scorer.g[v] == r]
    logs = []
    if len(nodes_r) < 2:
        k, L = scorer.score()
        return logs, k, L
    for v in nodes_r:                       # seed: ~half to the new label
        if rng.random() < 0.5:
            scorer.move_and_score(v, rp)
            logs.append(scorer._undo)
    for _ in range(inner_sweeps):           # refine over ALL groups
        rng.shuffle(nodes_r)
        for v in nodes_r:
            loglh, _ = scorer.conditional_scores(v, max_n_groups)
            w = _np.exp((loglh - loglh.max()) / inner_T)
            w /= w.sum()
            b = int(rng.choice(max_n_groups, p=w))
            if b != scorer.g[v]:
                scorer.move_and_score(v, b)
                logs.append(scorer._undo)
    k, L = scorer.score()
    return logs, k, L


def _merge_into(scorer, s, r):
    """Move every node of group s into group r. Returns (logs, opt_k, loglh)."""
    logs = []
    k, L = scorer.score()
    for v in [n for n in scorer.nodes if scorer.g[n] == s]:
        k, L = scorer.move_and_score(v, r)
        logs.append(scorer._undo)
    return logs, k, L


def merge_split_hog_detection(
        paths,
        constraint,
        max_order,
        max_n_groups,
        start_node_to_group=None,
        n_rounds=15,
        split_inner_sweeps=3,
        inner_temperature=1.0,
        gibbs_temperature=0.2,
        merge_sample=4,
        split_global=False,
        gibbs_occupied_only=False,
        group_alpha_0=1,
        emissions_alpha_0=1,
        partition_prior=False,
        emission_weight=1.0,
        emission_model='dirichlet',
        emission_c=1.0,
        progress=True,
):
    """Group detection with merge-split moves for better optima.

    Each round: (A) one collapsed-Gibbs sweep (local refinement), then
    (B) try to split every occupied group (restricted-Gibbs proposal), then
    (C) try the best merge for every occupied group. Merge/split are accepted
    greedily (any improvement); their value is reaching partitions -- with a
    different number of groups -- that single-node moves cannot easily reach.

    `gibbs_temperature` controls the inner Gibbs sweeps and may be a float or a
    (T_start, T_end) pair annealed geometrically across rounds -- combining the
    two complementary escapes: annealing diversifies the single-node refinement
    (shallow basins) while merge-split changes the partition's topology (group
    count) that no single-node temperature can reach.

    Supports NoConstraint / NetworkConstraint. Returns
    (opt_k_best, node_to_group_best, loglh_list).
    """
    nodes = _canonical_nodes(paths._nodes)
    if constraint is None:
        constraint = _NoConstraint(nodes)
    assert isinstance(constraint, (_NoConstraint, _NetworkConstraint)), \
        "constraint must be None, NoConstraint or NetworkConstraint."

    if start_node_to_group is None:
        node_to_group_current = {n: _np.random.randint(max_n_groups) for n in nodes}
    else:
        node_to_group_current = dict(start_node_to_group)

    scorer = IncrementalHOGScorer(
        paths, nodes, max_order, node_to_group_current,
        group_alpha_0=group_alpha_0, emissions_alpha_0=emissions_alpha_0,
        constraint=constraint, partition_prior=partition_prior,
        emission_weight=emission_weight, emission_model=emission_model,
        emission_c=emission_c)

    # per-round temperature for the inner Gibbs sweeps (geometric anneal if a
    # (T_start, T_end) pair is given); the merge/split acceptance stays greedy
    # because those deltas are hundreds of nats -- temperature there is a no-op.
    if isinstance(gibbs_temperature, (tuple, list)):
        t0, t1 = float(gibbs_temperature[0]), float(gibbs_temperature[1])
        if n_rounds > 1:
            gibbs_schedule = [t0 * (t1 / t0) ** (s / (n_rounds - 1))
                              for s in range(n_rounds)]
        else:
            gibbs_schedule = [t1]
    else:
        gibbs_schedule = [float(gibbs_temperature)] * n_rounds

    opt_k_current, loglh_current = scorer.score()
    loglh_best = loglh_current
    opt_k_best = opt_k_current
    node_to_group_best = dict(scorer.g)
    loglh_list = [loglh_current]
    rng = _np.random

    def track():
        nonlocal loglh_best, opt_k_best, node_to_group_best
        if loglh_current > loglh_best:
            loglh_best = loglh_current
            opt_k_best = opt_k_current
            node_to_group_best = dict(scorer.g)
        loglh_list.append(loglh_current)

    rounds = _tqdm(range(n_rounds)) if progress else range(n_rounds)
    for rnd in rounds:
        T_gibbs = gibbs_schedule[rnd]
        # (A) collapsed-Gibbs sweep -- local refinement. With gibbs_occupied_only
        # the sweep refines among *occupied* groups (it does not create groups),
        # so free labels remain and splits become the group-creation mechanism.
        order = list(nodes)
        rng.shuffle(order)
        if gibbs_occupied_only:
            cand = _occupied_groups(scorer)
            for v in order:
                sc = scorer.conditional_scores_subset(v, cand)
                Ls = _np.array([s[1] for s in sc])
                w = _np.exp((Ls - Ls.max()) / T_gibbs)
                w /= w.sum()
                j = int(rng.choice(len(cand), p=w))
                b_star = cand[j]
                if b_star != scorer.g[v]:
                    opt_k_current, loglh_current = scorer.move_and_score(v, b_star)
                else:
                    loglh_current = float(Ls[j])
                    opt_k_current = int(sc[j][0])
                track()
        else:
            for v in order:
                loglh, opt_k = scorer.conditional_scores(v, max_n_groups)
                w = _np.exp((loglh - loglh.max()) / T_gibbs)
                w /= w.sum()
                b_star = int(rng.choice(max_n_groups, p=w))
                if b_star != scorer.g[v]:
                    opt_k_current, loglh_current = scorer.move_and_score(v, b_star)
                else:
                    loglh_current = float(loglh[b_star])
                    opt_k_current = int(opt_k[b_star])
                track()

        # (B) try to split each occupied group (greedy accept)
        for r in _occupied_groups(scorer):
            if scorer.group_size.get(r, 0) < 2:
                continue
            rp = _free_group_label(scorer, max_n_groups)
            if rp is None:
                break
            if split_global:
                logs, k, L = _split_global_refine(
                    scorer, r, rp, split_inner_sweeps, inner_temperature, rng,
                    max_n_groups)
            else:
                logs, k, L = _restricted_split(
                    scorer, r, rp, split_inner_sweeps, inner_temperature, rng)
            if L > loglh_current + 1e-9:
                opt_k_current, loglh_current = k, L
            else:
                scorer.revert_moves(logs)
            track()

        # (C) try the best merge for each occupied group (greedy accept)
        for s in _occupied_groups(scorer):
            if scorer.group_size.get(s, 0) == 0:
                continue
            others = [grp for grp in _occupied_groups(scorer) if grp != s]
            if not others:
                break
            if len(others) > merge_sample:
                others = list(rng.choice(others, merge_sample, replace=False))
            best_r, best_L, best_k = None, loglh_current, opt_k_current
            for r in others:
                logs, k, L = _merge_into(scorer, s, r)
                scorer.revert_moves(logs)
                if L > best_L + 1e-9:
                    best_L, best_r, best_k = L, r, k
            if best_r is not None:
                _merge_into(scorer, s, best_r)
                opt_k_current, loglh_current = best_k, best_L
            track()

    return opt_k_best, node_to_group_best, loglh_list



def order_by_bayes_factor(per_order_loglh, eps=150.0):
    """Select the Markov order by the paper's Bayes-factor rule: the LARGEST
    order k that is at least `eps` times more likely than every SMALLER order,
    i.e. LH(k) >= LH(j) + log(eps) for all j < k (Kass & Raftery "very strong"
    threshold eps = 150). eps = 1 recovers the "beats all smaller orders"
    (near-argmax) criterion. This matches bmon.opt_order_bayes_factors but takes
    a precomputed LH vector (e.g. from IncrementalHOGScorer.per_order_loglh),
    so it can report the order consistently with the paper for any partition --
    the reference search (MH_hog_detection) instead reported argmax (eps=1)."""
    import math
    log_eps = math.log(eps)
    opt = 0
    for k in range(1, len(per_order_loglh)):
        if all(per_order_loglh[k] >= per_order_loglh[j] + log_eps
               for j in range(k)):
            opt = k
    return opt
