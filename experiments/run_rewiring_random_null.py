"""Null control for the cross-hop dependency experiment (Section 6.2).

``run_rewiring.py`` greedily adds the non-edge that most decreases NB^(k) at
a target order and tracks NB at every order as it does so (Figure 3/9's
correlations, Figure 12's relative changes). Adding edges shortens distances
mechanically, so some of the propagation to other orders could be a generic
effect of edge addition rather than something specific to targeting NB^(k).
This control adds the same number of non-edges **uniformly at random**
instead, with ``n_repeats`` independent draws per dataset, and tracks the
same NB trajectories, so the two can be compared directly (e.g. the final
relative change of each NB^(k), as in Figure 12).

Outputs ``results/<dataset>/rewiring_random_null.csv``.
"""

from __future__ import annotations

import argparse

import numpy as np

from _common import dataset_dir, datasets, evaluation, full_graph_structure, khop, write_rows

from khopfair.config import MAIN_DATASETS, N_REWIRING_EDGES
from khopfair.splits import sample_non_edges


def run(dataset: str, n_edges: int, n_repeats: int, overwrite: bool) -> None:
    target = dataset_dir(dataset) / "rewiring_random_null.csv"
    if target.exists() and not overwrite:
        print(f"{dataset}: cached")
        return

    G = datasets.load(dataset)
    K, _ = full_graph_structure(dataset, G)
    sensitive = datasets.sensitive_vector(G)
    rows = []

    for repeat in range(n_repeats):
        rng = np.random.default_rng(repeat)
        new_edges = sample_non_edges(G, n_edges, rng)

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
                        "repeat": repeat,
                        "iteration": iteration,
                        "k": k,
                        "NB": value,
                    }
                )
        print(f"{dataset} random-null repeat={repeat}: {len(new_edges)} edges added")

    write_rows(target, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--n-edges", type=int, default=N_REWIRING_EDGES)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for dataset in args.datasets:
        run(dataset, args.n_edges, args.n_repeats, args.overwrite)


if __name__ == "__main__":
    main()
