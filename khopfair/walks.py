"""Weighted random-walk backbone shared by Node2Vec, FairWalk and CrossWalk.

These three methods differ *only* in the transition probabilities they put on
the edges: uniform for Node2Vec, group-balanced for FairWalk, boundary-biased
for CrossWalk.  Running them on one walk engine and one Word2Vec configuration
makes the comparison attributable to the fairness mechanism alone.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from gensim.models import Word2Vec

from .config import (
    EMBEDDING_DIM,
    WALK_EPOCHS,
    WALK_LENGTH,
    WALK_WINDOW,
    WALKS_PER_NODE,
)


class WalkEngine:
    """Vectorised weighted random walks over a CSR transition structure."""

    def __init__(self, weights: sp.csr_matrix):
        W = sp.csr_matrix(weights, dtype=np.float64)
        W.eliminate_zeros()
        self.indptr = W.indptr
        self.indices = W.indices
        self.data = W.data
        self.n = W.shape[0]

        # Globally increasing cumulative weights: within a node's slice the
        # values increase, so one global searchsorted samples every walk at
        # once (the slice of node i starts at cumulative[indptr[i]-1]).
        self.cumulative = np.cumsum(self.data)
        self.offsets = np.concatenate([[0.0], self.cumulative])[self.indptr]
        self.totals = np.asarray(W.sum(axis=1)).ravel()
        self.degrees = np.diff(self.indptr)

    def _step(self, current: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        nxt = current.copy()
        movable = self.degrees[current] > 0
        if not movable.any():
            return nxt

        src = current[movable]
        targets = self.offsets[src] + rng.random(src.shape[0]) * self.totals[src]
        positions = np.searchsorted(self.cumulative, targets, side="left")
        positions = np.clip(positions, self.indptr[src], self.indptr[src + 1] - 1)
        nxt[movable] = self.indices[positions]
        return nxt

    def simulate(
        self,
        walk_length: int = WALK_LENGTH,
        walks_per_node: int = WALKS_PER_NODE,
        seed: int = 13,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        starts = np.tile(np.arange(self.n), walks_per_node)
        rng.shuffle(starts)

        walks = np.empty((starts.shape[0], walk_length + 1), dtype=np.int64)
        walks[:, 0] = starts
        for t in range(walk_length):
            walks[:, t + 1] = self._step(walks[:, t], rng)
        return walks


def embed_from_walks(
    walks: np.ndarray,
    n_nodes: int,
    dim: int = EMBEDDING_DIM,
    window: int = WALK_WINDOW,
    epochs: int = WALK_EPOCHS,
    seed: int = 13,
) -> np.ndarray:
    """Skip-gram embeddings from a walk corpus (single worker = reproducible)."""
    corpus = [[str(v) for v in walk] for walk in walks]
    model = Word2Vec(
        corpus,
        vector_size=dim,
        window=window,
        min_count=0,
        sg=1,
        negative=5,
        workers=1,
        seed=seed,
        epochs=epochs,
    )
    embeddings = np.zeros((n_nodes, dim), dtype=np.float32)
    for v in range(n_nodes):
        key = str(v)
        if key in model.wv:
            embeddings[v] = model.wv[key]
    return embeddings


def uniform_weights(A: sp.csr_matrix) -> sp.csr_matrix:
    """Row-normalised adjacency: the plain Node2Vec (p = q = 1) transitions."""
    W = sp.csr_matrix(A, dtype=np.float64)
    W.data[:] = 1.0
    degrees = np.asarray(W.sum(axis=1)).ravel()
    degrees[degrees == 0] = 1.0
    return sp.diags(1.0 / degrees) @ W
