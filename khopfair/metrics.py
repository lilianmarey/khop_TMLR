"""Fairness and bias metrics of Section 3.

The two central quantities are

* :math:`\\phi^{(k)}_{s \\to s'}` -- k-hop group exposure (Definition 3),
* :math:`NF^{(k)}` -- k-hop neighbourhood fairness gap (Definition 4),

and their purely structural counterpart :math:`NB^{(k)}` (Definition 5), which
is :math:`NF^{(k)}` evaluated on the k-hop indicator function instead of a
predictor.

Both a NumPy version (evaluation) and a Torch version (differentiable, used by
the mitigation losses) are provided; they implement exactly the same formula.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import roc_auc_score


# --------------------------------------------------------------------------
# NumPy: evaluation
# --------------------------------------------------------------------------
def _one_hot(sensitive: np.ndarray, groups: list[int]) -> np.ndarray:
    lookup = {s: j for j, s in enumerate(groups)}
    M = np.zeros((len(sensitive), len(groups)), dtype=np.float64)
    M[np.arange(len(sensitive)), [lookup[s] for s in sensitive]] = 1.0
    return M


def group_exposure(
    A_tilde_k: sp.spmatrix,
    sensitive: np.ndarray,
    scores=None,
    groups: list[int] | None = None,
) -> np.ndarray:
    """:math:`\\phi^{(k)}_{s \\to s'}` as a ``[|S|, |S|]`` array.

    ``phi[i, j]`` is the average, over nodes ``v`` of group ``groups[i]`` with a
    non-empty k-hop neighbourhood, of the share of ``v``'s k-hop budget that
    goes to group ``groups[j]``:

    ``f_{s'}(v) = sum_{v' in N^(k)(v), S(v')=s'} h(v, v') / |N^(k)(v)|``

    With ``scores=None`` (``h`` replaced by the k-hop indicator) this is the
    structural quantity behind :math:`NB^{(k)}`.

    The denominator is always the *full* neighbourhood size ``|N^(k)(v)|``,
    including k-hop neighbours whose predicted probability happens to be zero.
    """
    groups = sorted(set(sensitive.tolist())) if groups is None else groups
    S = _one_hot(sensitive, groups)

    A = sp.csr_matrix(A_tilde_k)
    counts = np.asarray(A @ S)                      # |N^(k)(v) inter V_s'|
    if scores is None:
        weighted = counts
    else:
        weighted = np.asarray(A.multiply(scores) @ S)

    degree = counts.sum(axis=1)                      # |N^(k)(v)|
    has_neighbours = degree > 0

    phi = np.zeros((len(groups), len(groups)), dtype=np.float64)
    if not has_neighbours.any():
        return phi

    f = np.zeros_like(weighted, dtype=np.float64)
    f[has_neighbours] = weighted[has_neighbours] / degree[has_neighbours, None]

    for i, s in enumerate(groups):
        members = has_neighbours & (sensitive == s)
        if members.any():
            phi[i] = f[members].mean(axis=0)
    return phi


def fairness_gap(phi: np.ndarray) -> float:
    """``max_s max_{s1 != s2} |phi[s1, s] - phi[s2, s]|`` (Definitions 4 and 5).

    For each target group (column) the inner maximum over pairs of source
    groups is simply the column's range.
    """
    if phi.shape[0] < 2:
        return 0.0
    return float(np.max(phi.max(axis=0) - phi.min(axis=0)))


def neighborhood_fairness(A_tilde_k, sensitive, scores, groups=None) -> float:
    """:math:`NF^{(k)}(h)` -- predictive k-hop fairness gap (Definition 4)."""
    return fairness_gap(group_exposure(A_tilde_k, sensitive, scores, groups))


def structural_bias(A_tilde_k, sensitive, groups=None) -> float:
    """:math:`NB^{(k)}(G)` -- k-hop structural bias (Definition 5)."""
    return fairness_gap(group_exposure(A_tilde_k, sensitive, None, groups))


# --------------------------------------------------------------------------
# scale-free and composition-controlled variants: NF is
# mechanically tied to the magnitude of the predictor's scores -- a constant
# predictor h=c gives NF^(k)(c) = c * NB^(k) exactly).
# --------------------------------------------------------------------------
def mean_score_at_distance(A_tilde_k: sp.spmatrix, scores) -> float:
    """Average predicted score over the k-hop pairs, one node, one vote.

    :math:`\\bar\\phi^{(k)}(h) = \\frac{1}{|V^{(k)}|}\\sum_{v \\in V^{(k)}}
    \\frac{1}{|N^{(k)}(v)|}\\sum_{v' \\in N^{(k)}(v)} h(v, v')`, the uniform
    (not group-conditioned) counterpart of :func:`group_exposure`'s columns
    summed. For ``scores`` equal to the k-hop indicator itself this is 1 by
    construction, which is what makes :func:`neighborhood_fairness_scalefree`
    recover :math:`NB^{(k)}` for *any* constant predictor, not just ``c=0.5``.
    """
    A = sp.csr_matrix(A_tilde_k)
    counts = np.asarray((A > 0).sum(axis=1)).ravel()
    weighted = np.asarray(A.multiply(scores).sum(axis=1)).ravel()
    has_neighbours = counts > 0
    if not has_neighbours.any():
        return float("nan")
    f = weighted[has_neighbours] / counts[has_neighbours]
    return float(f.mean())


def neighborhood_fairness_scalefree(A_tilde_k, sensitive, scores, groups=None) -> float:
    """``NF^(k)(h)`` divided by the mean predicted score at distance k.

    Scale-free: invariant to ``h -> c * h`` for any ``c > 0``. A constant
    predictor ``h = c`` gives exactly ``NB^(k)`` under this variant, for
    every ``c``, instead of ``c * NB^(k)``.
    """
    nf = neighborhood_fairness(A_tilde_k, sensitive, scores, groups)
    scale = mean_score_at_distance(A_tilde_k, scores)
    return float(nf / scale) if scale > 0 else float("nan")


def neighborhood_fairness_composition(A_tilde_k, sensitive, scores, groups=None) -> float:
    """Gap between groups in their mean score *per target group* at distance k.

    Each node averages its scores over its k-hop neighbours of a given group,
    so the composition of the neighbourhood no longer enters: any constant
    predictor gets exactly 0, unlike ``NF^(k)`` and its scale-free variant.
    """
    groups = sorted(set(sensitive.tolist())) if groups is None else groups
    S = _one_hot(sensitive, groups)
    A = sp.csr_matrix(A_tilde_k)
    counts = np.asarray(A @ S)
    weighted = np.asarray(A.multiply(scores) @ S)
    gap = 0.0
    for j in range(len(groups)):
        means = []
        for s in groups:
            members = (sensitive == s) & (counts[:, j] > 0)
            if members.any():
                means.append((weighted[members, j] / counts[members, j]).mean())
        if len(means) >= 2:
            gap = max(gap, max(means) - min(means))
    return float(gap)


# --------------------------------------------------------------------------
# aggregated k-hop metrics (Section 6.2)
# --------------------------------------------------------------------------
def mean_nf(nf_by_k: dict[int, float]) -> float:
    """:math:`\\overline{NF}` -- unweighted average over all orders."""
    return float(np.mean(list(nf_by_k.values()))) if nf_by_k else float("nan")


def weighted_nf(nf_by_k: dict[int, float], nb_by_k: dict[int, float]) -> float:
    """:math:`\\widetilde{NF} = \\sum_k NB^{(k)} NF^{(k)} / |K|`.

    Each order's gap is weighted by the graph's structural bias at that order
    and the sum is divided by the number of orders. This is not a weighted
    average -- the weights sum to ``sum_k NB^(k) / |K|`` -- so it is not
    comparable in scale to :func:`mean_nf`; it is the quantity the aggregated
    post-processing minimises and the one the paper reports.
    """
    ks = [k for k in nf_by_k if k in nb_by_k]
    if not ks:
        return float("nan")
    return float(sum(nb_by_k[k] * nf_by_k[k] for k in ks) / len(ks))


# --------------------------------------------------------------------------
# dyadic metrics (Definition 1) and performance
# Statistical parity (SP) and equal opportunity (EO).
# --------------------------------------------------------------------------
def _scores_of(pairs, scores) -> np.ndarray:
    if sp.issparse(scores):
        scores = scores.tocsr()
        return np.asarray(
            [float(scores[u, v]) for u, v in pairs], dtype=np.float64
        )
    return np.asarray([float(scores[u, v]) for u, v in pairs], dtype=np.float64)


def auc(pos_pairs, neg_pairs, scores) -> float:
    y_true = np.r_[np.ones(len(pos_pairs)), np.zeros(len(neg_pairs))]
    y_score = np.r_[_scores_of(pos_pairs, scores), _scores_of(neg_pairs, scores)]
    return float(roc_auc_score(y_true, y_score))


def hits_at_k(pos_pairs, neg_pairs, scores, k: int) -> float:
    """Share of positive pairs scored above the k-th best negative (OGB protocol)."""
    negatives = _scores_of(neg_pairs, scores)
    if len(negatives) < k:
        return float("nan")
    threshold = np.sort(negatives)[-k]
    return float(np.mean(_scores_of(pos_pairs, scores) > threshold))


def _dyadic_gap(pairs, scores, sensitive) -> float:
    values = _scores_of(pairs, scores)
    same = np.array([sensitive[u] == sensitive[v] for u, v in pairs])
    if same.all() or (~same).all():
        return float("nan")
    return float(abs(values[same].mean() - values[~same].mean()))


def statistical_parity(pos_pairs, neg_pairs, scores, sensitive) -> float:
    """``SP`` of Definition 1, over test edges and sampled non-edges.

    Known as demographic parity in the fairness literature; we use the
    statistical-parity name and the ``SP`` symbol throughout.
    """
    return _dyadic_gap(list(pos_pairs) + list(neg_pairs), scores, sensitive)


def equal_opportunity(pos_pairs, scores, sensitive) -> float:
    """``EO`` of Definition 1, over test edges only (``Y = 1``)."""
    return _dyadic_gap(list(pos_pairs), scores, sensitive)


# --------------------------------------------------------------------------
# Torch: differentiable version used by the mitigation losses
# --------------------------------------------------------------------------
def group_exposure_torch(
    rows: torch.Tensor,
    cols: torch.Tensor,
    values: torch.Tensor,
    sensitive: torch.Tensor,
    n_groups: int,
    n_nodes: int,
) -> torch.Tensor:
    """Differentiable ``phi`` from an undirected k-hop edge list.

    ``rows``/``cols`` hold each k-hop pair once (upper triangle); the pair is
    mirrored internally so that both endpoints get the exposure.
    """
    src = torch.cat([rows, cols])
    dst = torch.cat([cols, rows])
    val = torch.cat([values, values])

    flat = src * n_groups + sensitive[dst]
    size = n_nodes * n_groups

    weighted = torch.zeros(size, device=values.device, dtype=values.dtype)
    weighted.scatter_add_(0, flat, val)
    counts = torch.zeros(size, device=values.device, dtype=values.dtype)
    counts.scatter_add_(0, flat, torch.ones_like(val))

    weighted = weighted.view(n_nodes, n_groups)
    counts = counts.view(n_nodes, n_groups)

    degree = counts.sum(dim=1)
    has_neighbours = degree > 0
    f = weighted[has_neighbours] / degree[has_neighbours].unsqueeze(1)
    s_of_node = sensitive[has_neighbours]

    phi = []
    for g in range(n_groups):
        members = s_of_node == g
        phi.append(
            f[members].mean(dim=0)
            if bool(members.any())
            else torch.zeros(n_groups, device=values.device, dtype=values.dtype)
        )
    return torch.stack(phi)


def fairness_gap_torch(phi: torch.Tensor, tau: float = 1e-4) -> torch.Tensor:
    """Smooth surrogate of ``fairness_gap``.

    The exact gap is a max of absolute differences, which is non-smooth; a
    LogSumExp with temperature ``tau`` approximates it from above while keeping
    gradients informative (the paper's stability remark on ``l_post``).
    """
    n_groups = phi.shape[0]
    if n_groups < 2:
        return torch.zeros((), device=phi.device, dtype=phi.dtype)

    gaps = torch.stack(
        [
            torch.abs(phi[s1, s] - phi[s2, s])
            for s1 in range(n_groups)
            for s2 in range(s1 + 1, n_groups)
            for s in range(n_groups)
        ]
    )
    return torch.logsumexp(gaps / tau, dim=0) * tau
