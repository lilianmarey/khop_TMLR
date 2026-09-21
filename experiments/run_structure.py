"""Experiment 1a -- structural bias diagnosis.

Computes, on the *full* graph of each dataset:

* the set ``K`` of meaningful neighbourhood orders (Section 5, Datasets);
* the structural bias ``NB^(k)`` at every order (Definition 5);
* the three most structurally biased orders with k >= 2, which the mitigation
  experiments use as their target hops (Section 5.1).

Outputs ``results/<dataset>/structure.csv`` and ``results/<dataset>/target_k.json``.
"""

from __future__ import annotations

import argparse
import json

from _common import (
    dataset_dir,
    datasets,
    evaluation,
    full_graph_structure,
    khop,
    mitigation_orders,
    select_target_hops,
    write_rows,
)

from khopfair.config import SCALABILITY_DATASETS


def run(dataset: str) -> dict:
    G = datasets.load(dataset)
    K, matrices = full_graph_structure(dataset, G)
    sensitive = datasets.sensitive_vector(G)

    coverage = khop.khop_coverage(matrices)
    nb = evaluation.structural_bias_profile(matrices, K, sensitive)
    targets = select_target_hops(nb)

    rows = [
        {
            "dataset": dataset,
            "k": k,
            "NB": nb[k],
            "coverage": coverage[k],
            "n_pairs": int(matrices[k].nnz // 2),
            "is_target": k in targets,
        }
        for k in K
    ]
    write_rows(dataset_dir(dataset) / "structure.csv", rows)

    summary = {
        "dataset": dataset,
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "n_groups": len(set(sensitive.tolist())),
        "group_sizes": {
            str(s): int((sensitive == s).sum()) for s in sorted(set(sensitive.tolist()))
        },
        "K": K,
        "K_mitigation": mitigation_orders(K),
        "target_k": targets,
        "NB": {str(k): nb[k] for k in K},
    }
    with open(dataset_dir(dataset) / "target_k.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print(
        f"{dataset:10s} n={summary['n_nodes']:6d} m={summary['n_edges']:7d} "
        f"K={K} target={targets}"
    )
    print(f"           NB={ {k: round(v, 4) for k, v in nb.items()} }")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=SCALABILITY_DATASETS)
    args = parser.parse_args()

    for dataset in args.datasets:
        run(dataset)


if __name__ == "__main__":
    main()
