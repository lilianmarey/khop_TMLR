"""Numbers of the worked example of Appendix C."""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from khopfair import khop, metrics  # noqa: E402

BLUE = ["A", "Q", "P1", "P2"]
RED = ["R1", "R2", "R3", "R4"]
EDGES = [
    ("A", "Q"), ("Q", "P1"), ("P1", "P2"), ("P1", "R1"), ("P1", "R2"),
    ("R1", "R2"), ("P2", "R3"), ("P2", "R4"), ("R3", "R4"),
]
AMONG_DIVERSE = [("P1", "R3"), ("P1", "R4"), ("P2", "R1"), ("P2", "R2")]
REACHING_SEGREGATED = [("A", "R1"), ("A", "R2"), ("Q", "R1"), ("Q", "R2")]


def segregated(graph: nx.Graph) -> list[str]:
    return sorted(v for v in graph if len({graph.nodes[u]["group"] for u in graph[v]}) == 1)


def main() -> None:
    graph = nx.Graph()
    graph.add_nodes_from(BLUE, group=0)
    graph.add_nodes_from(RED, group=1)
    graph.add_edges_from(EDGES)
    nodes = sorted(graph)
    index = {v: i for i, v in enumerate(nodes)}
    sensitive = np.array([graph.nodes[v]["group"] for v in nodes])
    orders = list(range(1, nx.diameter(graph) + 1))
    matrices = khop.khop_matrices(nx.relabel_nodes(graph, index), max(orders))
    print("segregated:", segregated(graph))
    print("NB:", {k: round(metrics.structural_bias(matrices[k], sensitive), 3) for k in orders})
    print("distances:", {p: nx.shortest_path_length(graph, *p) for p in AMONG_DIVERSE + REACHING_SEGREGATED})
    for name, high, low in (("h1", AMONG_DIVERSE, REACHING_SEGREGATED), ("h2", REACHING_SEGREGATED, AMONG_DIVERSE)):
        scores = np.full((len(nodes), len(nodes)), 0.5)
        for pairs, value in ((high, 0.9), (low, 0.1)):
            for u, v in pairs:
                scores[index[u], index[v]] = scores[index[v], index[u]] = value
        iu, ju = np.triu_indices(len(nodes), 1)
        same = sensitive[iu] == sensitive[ju]
        sp_gap = abs(scores[iu, ju][same].mean() - scores[iu, ju][~same].mean())
        after = graph.copy()
        after.add_edges_from(high)
        print(
            name, "SP", round(sp_gap, 4),
            "NF", {k: round(float(metrics.neighborhood_fairness(matrices[k], sensitive, scores)), 3) for k in orders},
            "still segregated", segregated(after),
        )


if __name__ == "__main__":
    main()
