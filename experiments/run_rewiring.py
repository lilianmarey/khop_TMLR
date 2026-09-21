"""Experiment 2 -- cross-hop dependencies of structural bias (Figure 3).

For each target order ``k``, greedily adds the non-edge whose gradient most
decreases ``NB^(k)`` (pre-processing loss with ``alpha = 0``), and records the
bias at *every* order after each addition.  Pearson correlations between those
trajectories quantify how mitigating one hop propagates to the others.

This is a purely structural experiment, so it runs on the full graph, as in the
rest of Section 6.1, and does not depend on a train/test split.

Outputs ``results/<dataset>/rewiring.csv``.
"""

from __future__ import annotations

import argparse

from _common import (
    dataset_dir,
    datasets,
    evaluation,
    full_graph_structure,
    khop,
    write_rows,
)

from khopfair.config import MAIN_DATASETS, N_REWIRING_EDGES
from khopfair.mitigation import KHopRewirer


def run(dataset: str, n_edges: int, overwrite: bool) -> None:
    target = dataset_dir(dataset) / "rewiring.csv"
    if target.exists() and not overwrite:
        print(f"{dataset}: cached")
        return

    G = datasets.load(dataset)
    K, _ = full_graph_structure(dataset, G)
    sensitive = datasets.sensitive_vector(G)
    rows = []

    for target_k in K:
        rewirer = KHopRewirer(G, target_k, sensitive)
        new_edges = rewirer.add_edges(n_edges)
        print(
            f"{dataset} target k={target_k}: {len(new_edges)} edges added "
            f"({rewirer.stop_reason})"
        )

        current = G.copy()
        for iteration in range(len(new_edges) + 1):
            if iteration > 0:
                current.add_edge(*new_edges[iteration - 1])
            matrices = khop.khop_matrices(current, max(K))
            profile = evaluation.structural_bias_profile(matrices, K, sensitive)
            for k, value in profile.items():
                rows.append(
                    {
                        "dataset": dataset,
                        "target_k": target_k,
                        "iteration": iteration,
                        "k": k,
                        "NB": value,
                    }
                )

    write_rows(target, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--n-edges", type=int, default=N_REWIRING_EDGES)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for dataset in args.datasets:
        run(dataset, args.n_edges, args.overwrite)


if __name__ == "__main__":
    main()
