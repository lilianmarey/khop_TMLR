"""Shared plumbing for the experiment scripts: caching, paths, logging."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from khopfair import datasets, evaluation, khop, splits  # noqa: E402
from khopfair.registry import build as registry_build  # noqa: E402
from khopfair.config import (  # noqa: E402
    K_COVERAGE_THRESHOLD,
    K_MAX_OVERRIDE,
    K_MAX_SEARCH,
    N_TARGET_HOPS,
    RESULTS_DIR,
    mitigation_orders,
)


def dataset_dir(dataset: str) -> Path:
    path = RESULTS_DIR / dataset
    path.mkdir(parents=True, exist_ok=True)
    return path


def seed_dir(dataset: str, seed: int, *parts: str) -> Path:
    path = RESULTS_DIR / dataset / f"seed_{seed}"
    for part in parts:
        path = path / part
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------
# k-hop structure, cached per graph
# --------------------------------------------------------------------------
def full_graph_structure(dataset: str, G: nx.Graph) -> tuple[list[int], dict]:
    """``K`` and the k-hop matrices of the *full* graph (Section 6.1)."""
    cache = dataset_dir(dataset) / "khop_full.pkl"
    k_max_search = K_MAX_OVERRIDE.get(dataset, K_MAX_SEARCH)
    K = khop.valid_k_values(
        G,
        threshold=K_COVERAGE_THRESHOLD,
        k_max_search=k_max_search,
        cache_path=cache,
    )
    matrices = khop.khop_matrices(G, max(K), cache_path=cache)
    return K, matrices


def train_graph_structure(dataset: str, seed: int, G_train: nx.Graph, k_max: int):
    """k-hop matrices of the *training* graph, used by the mitigation."""
    cache = seed_dir(dataset, seed) / "khop_train.pkl"
    return khop.khop_matrices(G_train, k_max, cache_path=cache)


def loss_weights(matrices: dict, orders: list[int], sensitive: np.ndarray) -> dict[int, float]:
    """Per-hop weights ``NB^(k) / |K_2|`` of the aggregated objective ``NF~``.

    ``NB^(k)`` is computed on ``matrices``, the k-hop structure the
    post-processing sees (training graph, or the reduced graph of the
    validation split), never on the full graph, whose test edges must stay
    hidden. The full-graph ``NB^(k)`` only weights the *reported* ``NF~``.
    """
    nb = evaluation.structural_bias_profile(matrices, orders, sensitive)
    return {k: nb[k] / len(orders) for k in orders}


def target_hops(dataset: str) -> dict:
    """The K / target-hop selection produced by ``run_structure.py``."""
    path = dataset_dir(dataset) / "target_k.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing -- run experiments/run_structure.py first"
        )
    with open(path) as fh:
        return json.load(fh)


def select_target_hops(nb_by_k: dict[int, float]) -> list[int]:
    """The three most structurally biased orders of K with k >= 2 (Section 5.1).

    Distance 1 is excluded: its pairs are existing edges, which a recommender
    never proposes (see ``config.MITIGATION_MIN_K``).
    """
    candidates = mitigation_orders(nb_by_k)
    ranked = sorted(candidates, key=lambda k: -nb_by_k[k])
    return sorted(ranked[:N_TARGET_HOPS])


# --------------------------------------------------------------------------
# scores on the evaluation support
# --------------------------------------------------------------------------
def score_path(dataset: str, seed: int, model: str) -> Path:
    return seed_dir(dataset, seed, "scores") / f"{model}.npz"


def save_scores(dataset: str, seed: int, model: str, scores: sp.csr_matrix) -> None:
    sp.save_npz(score_path(dataset, seed, model), sp.csr_matrix(scores))


def load_scores(dataset: str, seed: int, model: str) -> sp.csr_matrix:
    return sp.load_npz(score_path(dataset, seed, model)).tocsr()


def support_for(
    full_matrices: dict, train_matrices: dict, ks: list[int], split
) -> np.ndarray:
    """Every pair any metric or any mitigation step will touch.

    The union of the k-hop pairs of the full graph (evaluation, Section 6.1
    convention) and of the training graph (what post-processing is allowed to
    modify), plus the evaluation pairs.
    """
    blocks = [
        evaluation.support_pairs(full_matrices, ks),
        evaluation.support_pairs(train_matrices, ks),
        np.asarray(
            [sorted(p) for p in list(split.test_edges) + list(split.test_neg)],
            dtype=np.int64,
        ),
    ]
    return np.unique(np.vstack([b for b in blocks if b.size]), axis=0)


def write_rows(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


__all__ = [
    "RESULTS_DIR",
    "datasets",
    "evaluation",
    "khop",
    "splits",
    "dataset_dir",
    "seed_dir",
    "full_graph_structure",
    "train_graph_structure",
    "target_hops",
    "select_target_hops",
    "load_scores",
    "save_scores",
    "score_path",
    "support_for",
    "write_rows",
    "registry_build",
    "mitigation_orders",
    "loss_weights",
]
