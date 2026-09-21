"""Appendix B -- toy graphs with constant assortativity (Table 3).

The three toy graphs have the same number and type of edges, hence the same
assortativity ``a = 1/(4n+1) -> 0``, yet very different k-hop structures.  This
script checks the asymptotic entries of Table 3 numerically, by sweeping ``n``.

Outputs ``results/toy/toy_bias.csv``.
"""

from __future__ import annotations

import argparse

import networkx as nx

from _common import datasets, evaluation, khop, write_rows

from khopfair.config import RESULTS_DIR


def run(sizes: list[int]) -> None:
    rows = []
    for name, builder in datasets.TOY_GRAPHS.items():
        for n in sizes:
            G = builder(n)
            sensitive = datasets.sensitive_vector(G)
            matrices = khop.khop_matrices(G, 3)
            profile = evaluation.structural_bias_profile(matrices, [1, 2, 3], sensitive)

            rows.append(
                {
                    "graph": name,
                    "n": n,
                    "n_nodes": G.number_of_nodes(),
                    "n_edges": G.number_of_edges(),
                    "assortativity": nx.attribute_assortativity_coefficient(
                        G, "sensitive"
                    ),
                    "one_over_4n_plus_1": 1.0 / (4 * n + 1),
                    **{f"NB{k}": profile[k] for k in (1, 2, 3)},
                }
            )
            print(
                f"toy {name} n={n:4d}  a={rows[-1]['assortativity']:+.4f}  "
                f"NB1={profile[1]:.4f} NB2={profile[2]:.4f} NB3={profile[3]:.4f}"
            )

    write_rows(RESULTS_DIR / "toy" / "toy_bias.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", nargs="*", type=int, default=[5, 10, 20, 50, 100, 200, 500]
    )
    args = parser.parse_args()
    run(args.sizes)


if __name__ == "__main__":
    main()
