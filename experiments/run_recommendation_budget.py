"""Recommendations with a fixed budget per node (Section 6.5).

``NF^(k)`` scales with ``h -> c h`` although the ranking does not change. This
experiment only uses rankings. Each node receives its ``B`` best-scored pairs
among its non-neighbours of the training graph, and we measure:

* ``rec_gap``: the gap between groups in the share of their recommendations
  going to each group, over all candidates (invariant to any increasing
  transform of the scores);
* ``NF_rank``: the same gap with the list restricted to the k-hop neighbourhood,
  averaged over K_2 (and weighted by NB for ``NF_rank_weighted``);
* ``reach``: share of the segregated nodes receiving a recommendation towards
  a group absent from their neighbourhood;
* ``precision``: share of recommendations that are held-out edges.

Ties are broken by the unprocessed score for post-processed models (clipping
saturates them at 1), then at random.

Outputs ``results/recommendation_budget.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures"))

import _load  # noqa: E402
from _common import (  # noqa: E402
    RESULTS_DIR,
    datasets,
    load_scores,
    loss_weights,
    splits,
    target_hops,
    train_graph_structure,
)

from khopfair import metrics  # noqa: E402
from khopfair.config import (  # noqa: E402
    BASE_MODELS,
    FAIRNESS_BASELINES,
    LR,
    MAIN_DATASETS,
    N_ITER,
    SEEDS,
    mitigation_orders,
)
from khopfair.mitigation import DyadicPostProcessor, PostProcessor  # noqa: E402

BUDGETS = (1, 2, 5, 10, 20, 50)
#: budgets at which the slower rank-based gaps are also computed
RANK_BUDGETS = (5, 10, 20)
#: standard predictors whose post-processed versions are evaluated
CORRECTED_MODELS = ("GCN", "SAGE")


def validated_alpha(method: str, dataset: str, seed: int, model: str) -> float:
    frame = _load.chosen_alpha(method, [dataset], [seed])
    return float(frame[(frame["model"] == model) & (frame["seed"] == seed)]["alpha"].iloc[0])


def ranked_lists(support: sp.csr_matrix, primary: np.ndarray, secondary: np.ndarray, noise: np.ndarray, budget: int):
    """Per node, the ``budget`` best neighbours in ``support``."""
    lists = []
    for v in range(support.shape[0]):
        candidates = support.indices[support.indptr[v]:support.indptr[v + 1]]
        if len(candidates) == 0:
            lists.append(candidates)
            continue
        order = np.lexsort((noise[v, candidates], -secondary[v, candidates], -primary[v, candidates]))
        lists.append(candidates[order[:budget]])
    return lists


def gap_of(lists, sensitive: np.ndarray, groups: list[int]) -> float:
    """``fairness_gap`` of the share of each node's list going to each group."""
    lookup = {g: i for i, g in enumerate(groups)}
    shares = np.zeros((len(sensitive), len(groups)))
    served = np.zeros(len(sensitive), dtype=bool)
    for v, items in enumerate(lists):
        if len(items):
            served[v] = True
            for g in groups:
                shares[v, lookup[g]] = (sensitive[items] == g).mean()
    phi = np.zeros((len(groups), len(groups)))
    for s in groups:
        members = served & (sensitive == s)
        if members.any():
            phi[lookup[s]] = shares[members].mean(axis=0)
    return metrics.fairness_gap(phi)


def evaluate_method(train, orders, nb, adjacency, sensitive, groups, test_edges, primary, secondary, noise):
    n = adjacency.shape[0]
    candidates = sum(sp.csr_matrix(train[k]) for k in orders)
    candidates = sp.csr_matrix((candidates > 0).astype(np.int8))
    neighbour_groups = [set(sensitive[adjacency.indices[adjacency.indptr[v]:adjacency.indptr[v + 1]]].tolist()) for v in range(n)]
    segregated = [v for v in range(n) if len(neighbour_groups[v]) == 1]
    rows = {}
    per_order = {k: ranked_lists(sp.csr_matrix(train[k]), primary, secondary, noise, max(RANK_BUDGETS)) for k in orders}
    overall = ranked_lists(candidates, primary, secondary, noise, max(BUDGETS))
    for budget in BUDGETS:
        lists = [items[:budget] for items in overall]
        recommended = sum(len(items) for items in lists)
        hits = sum((min(v, int(u)), max(v, int(u))) in test_edges for v, items in enumerate(lists) for u in items)
        reached = sum(bool(set(sensitive[lists[v]].tolist()) - neighbour_groups[v]) for v in segregated)
        rows[budget] = {
            "reach": reached / max(len(segregated), 1),
            "precision": hits / max(recommended, 1),
        }
        if budget in RANK_BUDGETS:
            by_order = {k: gap_of([items[:budget] for items in per_order[k]], sensitive, groups) for k in orders}
            rows[budget].update(
                rec_gap=gap_of(lists, sensitive, groups),
                NF_rank=float(np.mean(list(by_order.values()))),
                NF_rank_weighted=metrics.weighted_nf(by_order, nb),
            )
    return rows


def run(dataset: str, seeds: list[int]) -> list[dict]:
    meta = target_hops(dataset)
    K = meta["K"]
    orders = mitigation_orders(K)
    nb = {int(k): v for k, v in meta["NB"].items() if int(k) in orders}
    G = datasets.load(dataset)
    sensitive = datasets.sensitive_vector(G)
    groups = sorted(set(sensitive.tolist()))
    rows = []
    for seed in seeds:
        split = splits.make_split(dataset, G, seed)
        train = train_graph_structure(dataset, seed, split.G_train, max(K))
        adjacency = sp.csr_matrix(train[1])
        weights = loss_weights(train, orders, sensitive)
        test_edges = {tuple(sorted((int(a), int(b)))) for a, b in split.test_edges}
        rng = np.random.default_rng(seed)
        noise = rng.random(adjacency.shape)
        methods = {
            name: np.asarray(load_scores(dataset, seed, name).todense())
            for name in (*BASE_MODELS, *FAIRNESS_BASELINES, "MORAL")
        }
        for model in CORRECTED_MODELS:
            base = load_scores(dataset, seed, model)
            methods[f"{model}-NF"] = np.asarray(
                PostProcessor(train, orders, base, sensitive, weights=weights)
                .fit(n_iter=N_ITER, lr=LR, alpha=validated_alpha("aggregated", dataset, seed, model))
                .apply(base).todense()
            )
            dyadic = DyadicPostProcessor(train, orders, base, sensitive)
            dyadic.fit(n_iter=N_ITER, lr=LR, alpha=validated_alpha("dyadic", dataset, seed, model))
            methods[f"{model}-SP"] = np.asarray(dyadic.apply(base).todense())
        symmetric = rng.random(adjacency.shape)
        methods["random"] = np.triu(symmetric, 1) + np.triu(symmetric, 1).T
        for name, scores in methods.items():
            secondary = methods[name.split("-")[0]] if "-" in name else scores
            results = evaluate_method(train, orders, nb, adjacency, sensitive, groups, test_edges, scores, secondary, noise)
            for budget, values in results.items():
                rows.append({"dataset": dataset, "seed": seed, "model": name, "budget": budget, **values})
        print(f"{dataset} seed={seed}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--output", default="recommendation_budget.csv")
    args = parser.parse_args()
    rows = []
    for dataset in args.datasets:
        rows += run(dataset, args.seeds)
        pd.DataFrame(rows).to_csv(RESULTS_DIR / args.output, index=False)


if __name__ == "__main__":
    main()
