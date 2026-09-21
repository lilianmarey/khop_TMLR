"""Unified evaluation of a set of link-prediction scores.

Produces, for one (dataset, seed, model): AUC, the dyadic metrics SP and EO,
and the k-hop fairness gaps ``NF^(k)`` for every valid order ``k``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import metrics
from .config import HITS_KS
from .splits import Split


def upper_triangle_pairs(A: sp.spmatrix) -> np.ndarray:
    """The ``(i, j)``, ``i < j`` pairs carried by a symmetric sparse matrix."""
    coo = sp.coo_matrix(A)
    keep = coo.row < coo.col
    return np.vstack([coo.row[keep], coo.col[keep]]).T


def support_pairs(
    khop_matrices: dict[int, sp.spmatrix],
    ks: list[int],
    extra: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Every node pair a metric will ever read, deduplicated.

    That is: all pairs at distance ``k`` for ``k`` in ``ks`` (needed by
    ``NF^(k)``) plus the evaluation pairs (needed by AUC, SP and EO).
    """
    blocks = [upper_triangle_pairs(khop_matrices[k]) for k in ks]
    if extra:
        arr = np.asarray([sorted(p) for p in extra], dtype=np.int64)
        blocks.append(arr)
    pairs = np.vstack([b for b in blocks if b.size]) if blocks else np.zeros((0, 2), int)
    return np.unique(pairs, axis=0)


def evaluate(
    scores: sp.csr_matrix,
    split: Split,
    khop_matrices: dict[int, sp.spmatrix],
    ks: list[int],
    sensitive: np.ndarray,
) -> dict[str, float]:
    """All reported metrics for one scored graph."""
    groups = sorted(set(sensitive.tolist()))

    out: dict[str, float] = {
        "AUC": metrics.auc(split.test_edges, split.test_neg, scores),
        "SP": metrics.statistical_parity(
            split.test_edges, split.test_neg, scores, sensitive
        ),
        "EO": metrics.equal_opportunity(split.test_edges, scores, sensitive),
    }
    for cutoff in HITS_KS:
        out[f"Hits{cutoff}"] = metrics.hits_at_k(
            split.test_edges, split.test_neg, scores, cutoff
        )
    for k in ks:
        out[f"NF{k}"] = metrics.neighborhood_fairness(
            khop_matrices[k], sensitive, scores, groups
        )
    return out


def structural_bias_profile(
    khop_matrices: dict[int, sp.spmatrix],
    ks: list[int],
    sensitive: np.ndarray,
) -> dict[int, float]:
    """``NB^(k)`` for every order (Definition 5)."""
    groups = sorted(set(sensitive.tolist()))
    return {
        k: metrics.structural_bias(khop_matrices[k], sensitive, groups) for k in ks
    }
