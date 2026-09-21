"""k-hop structure: the matrices :math:`\\tilde{A}^{(k)}` of Section 4.

``(A_tilde_k)_ij = 1`` iff the shortest-path distance between ``v_i`` and
``v_j`` is exactly ``k``.

Two implementations are provided:

* :func:`khop_matrices` -- exact, sparse, non-differentiable.  Used everywhere
  the graph is fixed (metric evaluation, post-processing), which is the common
  case: Remark 1 of the paper notes that the structure is then constant across
  optimisation steps and can be cached.
* :func:`khop_matrix_soft` -- differentiable in the adjacency matrix, used by
  the pre-processing/rewiring experiment (Remark 2, Equation 1).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch


# --------------------------------------------------------------------------
# exact sparse computation
# --------------------------------------------------------------------------
def adjacency(G: nx.Graph) -> sp.csr_matrix:
    """Binary adjacency in canonical node order (0..n-1)."""
    A = nx.adjacency_matrix(G, nodelist=sorted(G.nodes())).astype(np.float32)
    A.data[:] = 1.0
    A.setdiag(0)
    A.eliminate_zeros()
    return A.tocsr()


def khop_matrices(
    G: nx.Graph | sp.spmatrix,
    k_max: int,
    cache_path: str | Path | None = None,
) -> dict[int, sp.csr_matrix]:
    """Exact k-hop indicator matrices for ``k = 1..k_max``.

    Computed by breadth-first level expansion on the sparse adjacency: the
    nodes at distance ``k`` are the neighbours of the distance-``k-1`` frontier
    that have not been reached at any smaller distance.  This is both exact and
    markedly sparser than raising ``A`` to the k-th power.
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            with open(cache_path, "rb") as fh:
                cached = pickle.load(fh)
            if all(k in cached for k in range(1, k_max + 1)):
                return {k: cached[k] for k in range(1, k_max + 1)}

    A = adjacency(G) if isinstance(G, nx.Graph) else sp.csr_matrix(G)
    n = A.shape[0]

    matrices = {1: A.copy()}
    # `seen` marks pairs already at distance <= current k, diagonal included so
    # that a node is never its own k-hop neighbour.
    seen = (A + sp.eye(n, format="csr", dtype=np.float32)).tocsr()
    seen.data[:] = 1.0
    frontier = A

    for k in range(2, k_max + 1):
        reached = (frontier @ A).tocsr()
        reached.data[:] = 1.0
        # remove everything already reached at a smaller distance
        frontier = (reached - reached.multiply(seen)).tocsr()
        frontier.eliminate_zeros()
        matrices[k] = frontier.copy()

        seen = (seen + frontier).tocsr()
        seen.data[:] = 1.0

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(matrices, fh)
    return matrices


def pairs_by_distance(
    G: nx.Graph | sp.spmatrix, ks: list[int], chunk_size: int = 1024
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Node pairs ``(i, j)``, ``i < j``, at exact distance ``k``, for each ``k``.

    Breadth-first search from every node, a block of sources at a time, with
    distances stored on one byte.  Unlike :func:`khop_matrices` this never
    builds the sparse products of the level expansion, whose intermediate
    results do not fit in memory on large graphs at large ``k`` (Deezer has
    about 85 million pairs at distance 5).
    """
    from scipy.sparse.csgraph import dijkstra

    A = adjacency(G) if isinstance(G, nx.Graph) else sp.csr_matrix(G)
    n = A.shape[0]
    wanted = sorted(set(ks))
    limit = max(wanted) + 0.5
    found: dict[int, tuple[list, list]] = {k: ([], []) for k in wanted}

    for start in range(0, n, chunk_size):
        sources = np.arange(start, min(start + chunk_size, n))
        dist = dijkstra(A, directed=False, unweighted=True, indices=sources, limit=limit)
        dist[~np.isfinite(dist)] = 0
        dist = dist.astype(np.uint8)
        for k in wanted:
            r, c = np.nonzero(dist == k)
            r = sources[r]
            keep = r < c
            found[k][0].append(r[keep].astype(np.int64))
            found[k][1].append(c[keep].astype(np.int64))

    return {
        k: (np.concatenate(rows), np.concatenate(cols))
        for k, (rows, cols) in found.items()
    }


def khop_coverage(matrices: dict[int, sp.csr_matrix]) -> dict[int, float]:
    """Fraction of nodes with a non-empty k-hop neighbourhood, per k."""
    return {
        k: float((np.diff(A.indptr) > 0).mean()) for k, A in matrices.items()
    }


def valid_k_values(
    G: nx.Graph,
    threshold: float = 0.5,
    k_max_search: int = 15,
    cache_path: str | Path | None = None,
) -> list[int]:
    """The set ``K`` of meaningful neighbourhood orders.

    Section 5 (Datasets): "we reduce K to the set of k such that at least half
    of the nodes have a non-empty k-hop neighborhood".  The set is truncated at
    the first k falling below the threshold, so that ``K`` stays an interval.
    """
    matrices = khop_matrices(G, k_max_search, cache_path=cache_path)
    coverage = khop_coverage(matrices)

    valid = []
    for k in range(1, k_max_search + 1):
        if coverage.get(k, 0.0) < threshold:
            break
        valid.append(k)
    return valid


# --------------------------------------------------------------------------
# differentiable computation (Equation 1)
# --------------------------------------------------------------------------
def soft_indicator(M: torch.Tensor, steepness: float = 100.0) -> torch.Tensor:
    """Smooth surrogate of ``chi(M) = 1{M > 0}``, differentiable in ``M``.

    ``chi`` is applied to walk-count matrices whose non-zero entries are >= 1,
    so a sigmoid centred at 1/2 separates 0 from >= 1 sharply while keeping a
    usable gradient.
    """
    return torch.sigmoid(steepness * (M - 0.5))


def khop_matrix_soft(
    A: torch.Tensor, k: int, steepness: float = 100.0
) -> torch.Tensor:
    """Differentiable :math:`\\tilde{A}^{(k)}` from a dense adjacency.

    Implements Equation 1: successive powers of ``A`` count the walks of a
    given length, and nodes reached at a smaller distance are removed.  Every
    operation preserves gradients with respect to ``A``.
    """
    if k == 1:
        return A * (1.0 - torch.eye(A.shape[0], device=A.device))

    powers = [A]
    for _ in range(2, k + 1):
        powers.append(powers[-1] @ A)

    # mask out every pair reachable in strictly fewer than k steps
    reached_before = torch.stack([soft_indicator(P, steepness) for P in powers[:-1]])
    mask = torch.prod(1.0 - reached_before, dim=0)
    mask = mask * (1.0 - torch.eye(A.shape[0], device=A.device))

    return soft_indicator(powers[-1] * mask, steepness)
