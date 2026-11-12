"""Exploratory -- do fair recommendations reach segregated nodes?

Section 3.1 argues that dyadic fairness promotes the most likely inter-group
edges, which land in neighbourhoods that are already diverse, and leaves
segregated nodes where they are.  This script measures it.

A node is *segregated* when it has at least one neighbour and all its
neighbours share the same sensitive attribute.  The count is taken over the
nodes that have at least one edge in the training graph: a node without any
training edge has no neighbourhood to speak of, and connecting it would
otherwise count as creating a segregated node.

Starting from the training graph and the scores ``P`` of a standard predictor,
each strategy adds ``--budget`` edges:

* ``top``         -- the most probable non-edges (reference, no fairness);
* ``dyadic``      -- the most probable *inter-group* non-edges (version 1);
* ``khop``        -- greedily, the non-edge whose recommendation most decreases
  ``NF~ = sum_k NB^(k) NF^(k) / |K|`` (version 2);
* ``khop_inter``  -- the same greedy, restricted to inter-group non-edges, so
  that it differs from ``dyadic`` only by the selection criterion;
* ``khop_likely`` -- the same greedy, restricted to the inter-group non-edges
  that the predictor classifies as links (score at least
  ``--likely-threshold``): a likelihood-aware compromise between ``dyadic``
  and ``khop_inter``. Restricting to the few most probable pairs instead does
  not work: their scores are already close to 1, so recommending them barely
  moves ``NF~``.

``NF~`` covers ``K_2`` (``config.MITIGATION_MIN_K``), as in the aggregated
post-processing; candidates are never at distance 1 anyway.

Candidates are pairs of nodes that both have a training edge.  Nodes without
one have degenerate embeddings, and N2V scores the pairs between them close
to 1: without this filter, ``top`` and ``dyadic`` recommend nothing but such
pairs.

Recommending a pair sets its score to 1.  As in the post-processing, the k-hop
structure is that of the training graph and stays fixed while edges are
selected, so a pair at distance ``k`` only moves ``NF^(k)`` (Property 3), and
the exact change of ``NF~`` can be computed for every candidate at once.

After each addition we record the number of segregated nodes, ``NF~`` of the
scores with the recommended pairs set to 1, and how many recommended pairs are
held-out test edges.

The strategies need a *ranking* of every candidate pair, which the stored
scores do not give.  ``run_models.py`` keeps float32 probabilities on the
evaluation support only, which is about a fifth of the candidates on Citeseer
(diameter 28).  Those probabilities also saturate: with SAGE, or with GCN on
Citeseer, hundreds to tens of thousands of inter-group pairs score exactly 1,
so "the 100 most probable" would be decided by tie-breaking.

The model is therefore retrained on the same split, with the same code and
seed, and every pair is scored as a *logit*.  Pairs are ranked by logit, and
the exposures use the float64 sigmoid of the logits.  Logits are cached next
to the results.  GPU training is not bit-for-bit reproducible, so the
retrained probabilities are compared with the stored ones on their common
support.  Remaining ties are broken at random, seeded by the split.

Outputs ``results/<dataset>/seed_<seed>/segregation/<model>.csv``.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "figures"))

from _common import (
    datasets,
    load_scores,
    loss_weights,
    registry_build,
    seed_dir,
    splits,
    target_hops,
    train_graph_structure,
    write_rows,
)

from khopfair.config import FAIRNESS_BASELINES, LR, N_ITER, SEEDS, mitigation_orders
from khopfair.mitigation import DyadicPostProcessor, PostProcessor

import _load  # figures/_load.py: alpha chosen on validation (noqa: E402)

STRATEGIES = (
    "top", "dyadic", "khop", "khop_inter", "khop_likely",
    # Controls: "dyadic" (most probable inter-group pairs) is a stylized
    # proxy, not what an actual fairness-aware method does, and the k-hop
    # greedy's node-level average could in principle be driven by its
    # preference for low-degree (hence often segregated) nodes rather than
    # by targeting segregation as such. These isolate both concerns.
    "random_inter",     # uniformly random inter-group pairs: a weaker, non-
                         # ranked control for "dyadic".
    "dyadic_segregated", # most probable inter-group pairs restricted to
                         # those incident to an *already segregated* node in
                         # the training graph: dyadic ranking, but
                         # structure-aware like the k-hop greedy.
    "low_degree",        # most probable inter-group pairs restricted to those
                         # incident to a node of the lowest degree quartile.
    "sp_post",           # most probable pairs under the model *after* SP
                         # post-processing (its own, real recommendations,
                         # not a proxy for "a fair method").
    "nf_post",           # most probable pairs under the model *after* NF~
                         # post-processing: the proposed method's own output.
    "fair_baseline",     # most probable pairs under the best-AUC
                         # fairness-aware baseline's own scores.
)
#: one strategy per fairness-aware baseline, independent of the standard model
BASELINE_STRATEGIES = tuple(f"baseline_{name}" for name in (*FAIRNESS_BASELINES, "MORAL"))
#: ``khop_likely`` only considers pairs scored at least this high.
LIKELY_THRESHOLD = 0.9
#: lowest-degree share of the tracked nodes targeted by ``low_degree``.
LOW_DEGREE_QUANTILE = 25
#: clipping saturates post-processed scores at 1: their ties are broken by the
#: model's original logit, the only ranking information they still carry.
POST_STRATEGIES = {"sp_post": "dyadic", "nf_post": "aggregated"}


class ExposureState:
    """Group exposures ``phi^(k)`` of a score matrix, updated pair by pair."""

    def __init__(self, matrices, ks, scores, sensitive, weights):
        self.ks = ks
        self.weights = weights
        self.sensitive = sensitive
        self.groups = sorted(set(sensitive.tolist()))
        self.group_index = np.searchsorted(self.groups, sensitive)
        n_groups = len(self.groups)

        self.degree = {}
        self.members = {}
        self.phi = {}
        for k in ks:
            A = sp.csr_matrix(matrices[k])
            degree = np.diff(A.indptr).astype(np.float64)
            one_hot = np.eye(n_groups)[self.group_index]
            weighted = np.asarray(A.multiply(scores) @ one_hot)
            has = degree > 0
            exposure = np.zeros_like(weighted)
            exposure[has] = weighted[has] / degree[has, None]
            members = np.array(
                [np.sum(has & (self.group_index == g)) for g in range(n_groups)],
                dtype=np.float64,
            )
            phi = np.zeros((n_groups, n_groups))
            for g in range(n_groups):
                mask = has & (self.group_index == g)
                if mask.any():
                    phi[g] = exposure[mask].mean(axis=0)
            self.degree[k] = degree
            self.members[k] = members
            self.phi[k] = phi

    @staticmethod
    def gap(phi: np.ndarray) -> np.ndarray:
        """Definition 4 on a stack of ``[..., G, G]`` exposure matrices."""
        return np.max(phi.max(axis=-2) - phi.min(axis=-2), axis=-1)

    def nf_tilde(self) -> float:
        return float(sum(self.weights[k] * self.gap(self.phi[k]) for k in self.ks))

    def increments(self, k, u, v, delta):
        """Changes of ``phi^(k)`` when the scores of pairs ``(u, v)`` rise by ``delta``."""
        gu, gv = self.group_index[u], self.group_index[v]
        inc_u = delta / (self.degree[k][u] * self.members[k][gu])
        inc_v = delta / (self.degree[k][v] * self.members[k][gv])
        return gu, gv, inc_u, inc_v

    def candidate_gains(self, k, u, v, delta) -> np.ndarray:
        """Exact change of ``NF~`` for each candidate pair at distance ``k``."""
        gu, gv, inc_u, inc_v = self.increments(k, u, v, delta)
        phi = np.broadcast_to(self.phi[k], (len(u),) + self.phi[k].shape).copy()
        rows = np.arange(len(u))
        phi[rows, gu, gv] += inc_u
        phi[rows, gv, gu] += inc_v
        return self.weights[k] * (self.gap(phi) - self.gap(self.phi[k]))

    def apply(self, k, u, v, delta) -> None:
        gu, gv, inc_u, inc_v = self.increments(
            k, np.array([u]), np.array([v]), np.array([delta])
        )
        self.phi[k][gu[0], gv[0]] += inc_u[0]
        self.phi[k][gv[0], gu[0]] += inc_v[0]


class SegregationCounter:
    """Segregated nodes of a graph that grows edge by edge."""

    def __init__(self, A: sp.csr_matrix, sensitive: np.ndarray):
        self.groups = sorted(set(sensitive.tolist()))
        self.group_index = np.searchsorted(self.groups, sensitive)
        one_hot = np.eye(len(self.groups))[self.group_index]
        self.counts = np.asarray(A @ one_hot)          # neighbours per group
        self.tracked = self.counts.sum(axis=1) > 0     # nodes with a training edge

    def add(self, u: int, v: int) -> None:
        self.counts[u, self.group_index[v]] += 1
        self.counts[v, self.group_index[u]] += 1

    def uniform(self) -> int:
        """Neighbours all in one group (the definition used here)."""
        kinds = (self.counts > 0).sum(axis=1)
        return int(np.sum(self.tracked & (kinds == 1)))

    def segregated_mask(self) -> np.ndarray:
        """Boolean mask of the currently segregated nodes (see :meth:`uniform`)."""
        kinds = (self.counts > 0).sum(axis=1)
        return self.tracked & (kinds == 1)

    def own_group_only(self) -> int:
        """Neighbours all in the node's own group (stricter variant)."""
        foreign = self.counts.sum(axis=1) - self.counts[
            np.arange(len(self.counts)), self.group_index
        ]
        return int(np.sum(self.tracked & (foreign == 0)))


def run_strategy(
    strategy, scores, logits, matrices, ks, weights, sensitive, split, budget,
    threshold=LIKELY_THRESHOLD, rank_logits=None, secondary=None,
):
    n = scores.shape[0]
    P = scores.copy()
    orders = mitigation_orders(ks)
    state = ExposureState(matrices, orders, P, sensitive, weights)
    counter = SegregationCounter(sp.csr_matrix(matrices[1]), sensitive)
    test_edges = {tuple(sorted(e)) for e in split.test_edges}
    rank_logits = logits if rank_logits is None else rank_logits
    secondary = rank_logits if secondary is None else secondary

    # distance of every pair in the training graph (0 = beyond K / unreachable)
    distance = np.zeros((n, n), dtype=np.int16)
    for k in ks:
        coo = sp.coo_matrix(matrices[k])
        distance[coo.row, coo.col] = k

    iu, ju = np.triu_indices(n, k=1)
    candidate = (distance[iu, ju] != 1) & counter.tracked[iu] & counter.tracked[ju]
    if strategy in ("dyadic", "khop_inter", "khop_likely", "random_inter", "dyadic_segregated", "low_degree"):
        candidate &= sensitive[iu] != sensitive[ju]
    if strategy == "dyadic_segregated":
        # static: segregation of the *training* graph, before any recommendation
        segregated0 = counter.segregated_mask()
        candidate &= segregated0[iu] | segregated0[ju]
    if strategy == "low_degree":
        degree = np.asarray((sp.csr_matrix(matrices[1]) > 0).sum(axis=1)).ravel()
        low = degree <= np.percentile(degree[counter.tracked], LOW_DEGREE_QUANTILE)
        candidate &= low[iu] | low[ju]
    iu, ju = iu[candidate], ju[candidate]
    if strategy == "khop_likely":
        keep = scores[iu, ju] >= threshold
        iu, ju = iu[keep], ju[keep]

    greedy = strategy.startswith("khop")
    if strategy == "random_inter":
        rng = np.random.default_rng(split.seed)
        order = rng.permutation(len(iu))[:budget]
        chosen = list(zip(iu[order], ju[order]))
    elif not greedy:
        # primary key: logit, descending; ties broken at random
        tie_break = np.random.default_rng(split.seed).random(len(iu))
        order = np.lexsort((tie_break, -secondary[iu, ju], -rank_logits[iu, ju]))[:budget]
        chosen = list(zip(iu[order], ju[order]))
    else:
        by_k = {}
        for k in orders:
            mask = distance[iu, ju] == k
            if mask.any():
                by_k[k] = {"u": iu[mask], "v": ju[mask], "alive": np.ones(mask.sum(), bool)}
        gains = {
            k: state.candidate_gains(k, c["u"], c["v"], 1.0 - P[c["u"], c["v"]])
            for k, c in by_k.items()
        }
        chosen = []

    rows = []
    added: list[tuple[int, int]] = []

    def record(step, pair=None):
        rows.append(
            {
                "strategy": strategy,
                "step": step,
                "segregated": counter.uniform(),
                "segregated_own": counter.own_group_only(),
                "tracked_nodes": int(counter.tracked.sum()),
                "NF_weighted": state.nf_tilde(),
                "test_hits": sum(p in test_edges for p in added),
                "inter_group": sum(sensitive[a] != sensitive[b] for a, b in added),
                "mean_score": float(np.mean([scores[a, b] for a, b in added]))
                if added
                else float("nan"),
                "u": -1 if pair is None else int(pair[0]),
                "v": -1 if pair is None else int(pair[1]),
                "distance": -1 if pair is None else int(distance[pair[0], pair[1]]),
            }
        )

    record(0)
    for step in range(1, budget + 1):
        if greedy:
            best_k, best_i, best_gain = None, None, np.inf
            for k, gain in gains.items():
                if not by_k[k]["alive"].any():
                    continue
                masked = np.where(by_k[k]["alive"], gain, np.inf)
                i = int(np.argmin(masked))
                if best_k is None or masked[i] < best_gain:
                    best_k, best_i, best_gain = k, i, masked[i]
            if best_k is None:
                print(f"    step {step}: no candidate left, stopping")
                break
            if best_gain >= 0:
                print(f"    step {step}: no candidate decreases NF~ (best {best_gain:+.2e})")
            c = by_k[best_k]
            u, v = int(c["u"][best_i]), int(c["v"][best_i])
            c["alive"][best_i] = False
        else:
            u, v = (int(x) for x in chosen[step - 1])

        k = int(distance[u, v])
        if k in state.phi:
            state.apply(k, u, v, 1.0 - P[u, v])
        P[u, v] = P[v, u] = 1.0
        counter.add(u, v)
        added.append((u, v))

        if greedy and k in gains:
            c = by_k[k]
            gains[k] = state.candidate_gains(k, c["u"], c["v"], 1.0 - P[c["u"], c["v"]])
        record(step, (u, v))
    return rows


def candidate_scores(dataset, seed, model, split, matrices):
    """Scores and logits of every node pair (see module docstring).

    Returns ``(P, L)``: probabilities (float64 sigmoid of the logits, used by
    the exposures) and logits (used for ranking).
    """
    stored = load_scores(dataset, seed, model).tocsr()
    n = stored.shape[0]
    ti, tj = np.triu_indices(n, k=1)

    cache = seed_dir(dataset, seed, "segregation") / f"{model}_logits.npy"
    if cache.exists():
        values = np.load(cache).astype(np.float64)
    else:
        predictor = registry_build(model, split).fit()
        values = predictor.score_pairs(np.stack([ti, tj], axis=1), logits=True)
        np.save(cache, values.astype(np.float32))
        values = values.astype(np.float64)

    L = np.zeros((n, n), dtype=np.float64)
    L[ti, tj] = values
    L[tj, ti] = values
    P = expit(L)

    coo = sp.triu(stored, k=1).tocoo()
    diff = np.abs(P[coo.row, coo.col] - coo.data)
    corr = np.corrcoef(P[coo.row, coo.col], coo.data)[0, 1]
    print(
        f"[{dataset} seed={seed}] {model}: retrained vs stored scores on "
        f"{coo.nnz:,} pairs -- mean |diff| {diff.mean():.4f}, "
        f"max {diff.max():.4f}, Pearson {corr:.4f}"
    )
    return P, L


def post_scores(strategy, dataset, seed, model, matrices, orders, scores, sensitive, weights):
    """``model``'s scores after post-processing, at the validated alpha.

    Reuses the already-recorded validation choice (``run_validation.py``);
    falls back to ``None`` (caller skips the strategy) if it is not available
    for this (dataset, seed, model).
    """
    chosen = _load.chosen_alpha(POST_STRATEGIES[strategy], [dataset], [seed])
    chosen = chosen[(chosen["model"] == model) & (chosen["seed"] == seed)]
    if chosen.empty:
        return None
    alpha = float(chosen["alpha"].iloc[0])
    if strategy == "sp_post":
        processor = DyadicPostProcessor(matrices, orders, scores, sensitive)
    else:
        processor = PostProcessor(matrices, orders, scores, sensitive, weights=weights)
    processor.fit(n_iter=N_ITER, lr=LR, alpha=alpha)
    return processor.apply(scores)


def best_fairness_baseline(dataset, seed) -> str | None:
    """The fairness-aware baseline with the highest AUC for this (dataset, seed)."""
    best_name, best_auc = None, -1.0
    for name in FAIRNESS_BASELINES:
        path = seed_dir(dataset, seed, "eval") / f"{name}.csv"
        if not path.exists():
            continue
        auc = float(pd.read_csv(path)["AUC"].iloc[0])
        if auc > best_auc:
            best_name, best_auc = name, auc
    return best_name


def run_one(dataset, seed, model, budget, overwrite, strategies=STRATEGIES,
            threshold=LIKELY_THRESHOLD):
    target = seed_dir(dataset, seed, "segregation") / f"{model}.csv"
    partial = tuple(strategies) != STRATEGIES
    if target.exists() and not overwrite and not partial:
        print(f"[{dataset} seed={seed}] {model} cached")
        return

    meta = target_hops(dataset)
    ks = meta["K"]
    orders = mitigation_orders(ks)

    G = datasets.load(dataset)
    sensitive = datasets.sensitive_vector(G)
    split = splits.make_split(dataset, G, seed)
    matrices = train_graph_structure(dataset, seed, split.G_train, max(ks))
    scores, logits = candidate_scores(dataset, seed, model, split, matrices)
    weights = loss_weights(matrices, orders, sensitive)

    rows = []
    for strategy in strategies:
        started = time.perf_counter()
        rank_logits = None
        secondary = None
        if strategy in POST_STRATEGIES:
            corrected = post_scores(strategy, dataset, seed, model, matrices, orders, scores, sensitive, weights)
            if corrected is None:
                print(f"[{dataset} seed={seed}] {model} {strategy}: no validated alpha, skipping")
                continue
            rank_logits = np.asarray(corrected.todense())
            secondary = logits
        elif strategy in BASELINE_STRATEGIES:
            rank_logits = np.asarray(load_scores(dataset, seed, strategy.removeprefix("baseline_")).todense())
        elif strategy == "fair_baseline":
            baseline = best_fairness_baseline(dataset, seed)
            if baseline is None:
                print(f"[{dataset} seed={seed}] {model} fair_baseline: no baseline available, skipping")
                continue
            rank_logits = np.asarray(load_scores(dataset, seed, baseline).todense())
            print(f"[{dataset} seed={seed}] {model} fair_baseline -> using {baseline}'s own scores")
        result = run_strategy(
            strategy, scores, logits, matrices, ks, weights, sensitive, split, budget,
            threshold=threshold, rank_logits=rank_logits, secondary=secondary,
        )
        for row in result:
            row.update({"dataset": dataset, "seed": seed, "model": model})
        rows.extend(result)
        first, last = result[0], result[-1]
        print(
            f"[{dataset} seed={seed}] {model} {strategy:6s} "
            f"segregated {first['segregated']} -> {last['segregated']}  "
            f"NF~ {first['NF_weighted']:.4f} -> {last['NF_weighted']:.4f}  "
            f"test hits {last['test_hits']}  inter-group {last['inter_group']}  "
            f"[{time.perf_counter() - started:.1f}s]"
        )
    if partial and target.exists():
        # keep the other strategies' rows, replace the recomputed ones
        kept = pd.read_csv(target)
        kept = kept[~kept["strategy"].isin(strategies)]
        rows = kept.to_dict("records") + rows
    write_rows(target, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=["polblogs"])
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--model", default="N2V")
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--strategies", nargs="*", default=list(STRATEGIES),
                        choices=STRATEGIES + BASELINE_STRATEGIES,
                        help="recompute only these, keeping the others' rows")
    parser.add_argument("--likely-threshold", type=float, default=LIKELY_THRESHOLD)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for dataset in args.datasets:
        for seed in args.seeds:
            run_one(dataset, seed, args.model, args.budget, args.overwrite,
                    tuple(args.strategies), args.likely_threshold)


if __name__ == "__main__":
    main()
