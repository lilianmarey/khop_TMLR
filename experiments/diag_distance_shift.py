"""Training-graph distance of the held-out edges (Appendix F.5).

Post-processing adjusts pairs by their distance in the *training* graph,
while NF^(k) is evaluated with distances in the *full* graph (Section 6.1
convention). Removing test edges can only increase distances, so a pair
corrected at training distance k can sit at a smaller distance in the full
graph -- test edges (full-graph distance 1 by construction) are the main
case, since removing the direct edge typically leaves a short detour through
a shared neighbour.

This script quantifies, per dataset (pooled over the 10 seeds):
* the distribution of training-graph distances of the held-out test edges
  (how many land at training distance 2, 3, ... or become unreachable within
  the search radius -- e.g. because the training graph splits into several
  connected components);
* the number of connected components of the training graph, since that is
  what drives the "unreachable" count.

Output: ``results/distance_shift.csv`` (one row per dataset) and a printed
summary. Not part of the main pipeline -- run on demand.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import dijkstra

from _common import RESULTS_DIR, datasets, khop, splits, write_rows

from khopfair.config import K_MAX_OVERRIDE, K_MAX_SEARCH, MAIN_DATASETS, SEEDS


def run(dataset: str) -> dict:
    G = datasets.load(dataset)
    k_max = K_MAX_OVERRIDE.get(dataset, K_MAX_SEARCH)

    dist_counts: dict[str, int] = {}
    n_test_total = 0
    n_components = []

    for seed in SEEDS:
        split = splits.make_split(dataset, G, seed)
        n_components.append(nx.number_connected_components(split.G_train))

        A_train = khop.adjacency(split.G_train)
        sources = sorted({u for u, _ in split.test_edges})
        idx = {u: i for i, u in enumerate(sources)}
        dist = dijkstra(
            A_train, directed=False, unweighted=True, indices=sources,
            limit=k_max + 0.5,
        )

        for u, v in split.test_edges:
            n_test_total += 1
            d = dist[idx[u], v]
            key = str(int(d)) if np.isfinite(d) else f"unreachable_within_{k_max}"
            dist_counts[key] = dist_counts.get(key, 0) + 1

    row = {
        "dataset": dataset,
        "n_test_edges_total": n_test_total,
        "n_components_train_mean": float(np.mean(n_components)),
        **{f"n_at_train_dist_{k}": dist_counts.get(str(k), 0) for k in range(2, k_max + 1)},
        "n_unreachable": dist_counts.get(f"unreachable_within_{k_max}", 0),
    }
    row["share_at_train_dist_2_pct"] = (
        100 * row["n_at_train_dist_2"] / n_test_total if n_test_total else float("nan")
    )
    row["share_unreachable_pct"] = (
        100 * row["n_unreachable"] / n_test_total if n_test_total else float("nan")
    )
    print(
        f"{dataset:10s} n_test={n_test_total:6d} "
        f"components(train, mean)={row['n_components_train_mean']:.1f} "
        f"at_dist_2={row['share_at_train_dist_2_pct']:.1f}% "
        f"unreachable={row['share_unreachable_pct']:.1f}%"
    )
    return row


def main() -> None:
    rows = [run(dataset) for dataset in MAIN_DATASETS]
    write_rows(RESULTS_DIR / "distance_shift.csv", rows)


if __name__ == "__main__":
    main()
