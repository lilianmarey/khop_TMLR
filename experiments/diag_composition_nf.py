"""How much of NF^(k) is inherited from k-hop composition (Section 6.1, Appendix D).

A constant predictor gives ``NF = c NB`` and ``NF_sf = NB`` exactly, so a
correlation between NB and NF_sf says nothing about what a predictor learned.
This script reports, for every method on the stored scores:

* ``NF``, the mean score at distance k, ``NF_sf`` and ``NF_comp``, the gap in
  mean score per target group, which is 0 for any constant predictor;
* constant and random reference predictors, at every order k >= 2;
* GCN mapped through MORAL's rank-to-score transform, so that MORAL can be
  compared with a predictor on the same score scale.

Outputs ``results/composition_nf.csv`` and ``results/composition_summary.csv``.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import scipy.sparse as sp

from _common import (
    RESULTS_DIR,
    datasets,
    full_graph_structure,
    load_scores,
    splits,
    target_hops,
)

from khopfair import metrics
from khopfair.config import BASE_MODELS, FAIRNESS_BASELINES, MAIN_DATASETS, SEEDS, mitigation_orders


def rank_transform(scores: sp.spmatrix) -> sp.csr_matrix:
    """MORAL's rank-to-score map ``(n - rank + 1) / n``, applied to any scores."""
    upper = sp.triu(scores, k=1).tocoo()
    n = len(upper.data)
    rank = np.empty(n, dtype=np.int64)
    rank[np.argsort(-upper.data, kind="stable")] = np.arange(1, n + 1)
    values = (n - rank + 1) / n
    rows = np.r_[upper.row, upper.col]
    cols = np.r_[upper.col, upper.row]
    return sp.coo_matrix((np.r_[values, values], (rows, cols)), shape=scores.shape).tocsr()


def reference(template: sp.spmatrix, kind: str, rng: np.random.Generator) -> sp.csr_matrix:
    upper = sp.triu(template, k=1).tocoo()
    values = np.full(upper.nnz, 0.5) if kind == "constant" else rng.random(upper.nnz)
    rows = np.r_[upper.row, upper.col]
    cols = np.r_[upper.col, upper.row]
    return sp.coo_matrix((np.r_[values, values], (rows, cols)), shape=template.shape).tocsr()


def run(dataset: str, seeds: list[int]) -> tuple[list[dict], list[dict]]:
    orders = mitigation_orders(target_hops(dataset)["K"])
    G = datasets.load(dataset)
    _, matrices = full_graph_structure(dataset, G)
    sensitive = datasets.sensitive_vector(G)
    groups = sorted(set(sensitive.tolist()))
    nb = {k: metrics.structural_bias(matrices[k], sensitive, groups) for k in orders}
    rows, summary = [], []
    for seed in seeds:
        split = splits.make_split(dataset, G, seed)
        rng = np.random.default_rng(seed)
        variants = {
            name: load_scores(dataset, seed, name).tocsr()
            for name in (*BASE_MODELS, *FAIRNESS_BASELINES, "MORAL")
        }
        variants["GCN_rank"] = rank_transform(variants["GCN"])
        variants["constant"] = reference(variants["GCN"], "constant", rng)
        variants["random"] = reference(variants["GCN"], "random", rng)
        for name, scores in variants.items():
            for k in orders:
                raw = metrics.neighborhood_fairness(matrices[k], sensitive, scores, groups)
                mean = metrics.mean_score_at_distance(matrices[k], scores)
                rows.append(
                    {
                        "dataset": dataset, "seed": seed, "model": name, "k": k, "NB": nb[k],
                        "NF": raw, "mean_score": mean, "NF_sf": raw / mean if mean > 0 else np.nan,
                        "NF_comp": metrics.neighborhood_fairness_composition(
                            matrices[k], sensitive, scores, groups
                        ),
                    }
                )
            summary.append(
                {
                    "dataset": dataset, "seed": seed, "model": name,
                    "AUC": metrics.auc(split.test_edges, split.test_neg, scores),
                    "SP": metrics.statistical_parity(split.test_edges, split.test_neg, scores, sensitive),
                    "EO": metrics.equal_opportunity(split.test_edges, scores, sensitive),
                }
            )
        print(f"{dataset} seed={seed}", flush=True)
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    args = parser.parse_args()
    rows, summary = [], []
    for dataset in args.datasets:
        by_k, by_model = run(dataset, args.seeds)
        rows += by_k
        summary += by_model
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "composition_nf.csv", index=False)
    pd.DataFrame(summary).to_csv(RESULTS_DIR / "composition_summary.csv", index=False)


if __name__ == "__main__":
    main()
