"""Train/test splitting and negative sampling.

A single :class:`Split` object is built per (dataset, seed) and shared by every
model and every metric, so that all methods are trained on the same edges,
score the same test pairs, and are compared against the same negatives.  This
is what "ensuring identical training conditions" (Section 5) requires.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.model_selection import train_test_split

from .config import RESULTS_DIR, TEST_SIZE


@dataclass
class Split:
    dataset: str
    seed: int
    G: nx.Graph
    G_train: nx.Graph
    train_edges: list[tuple[int, int]]
    test_edges: list[tuple[int, int]]
    train_neg: list[tuple[int, int]]
    test_neg: list[tuple[int, int]]

    @property
    def n_nodes(self) -> int:
        return self.G.number_of_nodes()

    @property
    def nodes(self) -> list[int]:
        return sorted(self.G.nodes())


def sample_non_edges(
    G: nx.Graph, n_samples: int, rng: np.random.Generator, forbidden: set | None = None
) -> list[tuple[int, int]]:
    """Uniformly sample node pairs that are not edges of ``G``.

    Rejection sampling; never enumerates the ``O(n^2)`` non-edges.
    """
    nodes = np.array(sorted(G.nodes()))
    existing = {(u, v) for u, v in G.edges()} | {(v, u) for u, v in G.edges()}
    if forbidden:
        existing |= set(forbidden) | {(v, u) for u, v in forbidden}

    sampled: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    max_attempts = 100 * max(n_samples, 1)
    attempts = 0

    while len(sampled) < n_samples and attempts < max_attempts:
        batch = rng.choice(nodes, size=(min(4 * n_samples, 100_000), 2))
        for u, v in batch:
            u, v = int(u), int(v)
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            if key in existing or key in seen:
                continue
            seen.add(key)
            sampled.append(key)
            if len(sampled) >= n_samples:
                break
        attempts += len(batch)

    if len(sampled) < n_samples:
        raise RuntimeError(
            f"could only sample {len(sampled)}/{n_samples} non-edges "
            f"(graph too dense?)"
        )
    return sampled


def make_split(dataset: str, G: nx.Graph, seed: int) -> Split:
    """Build the (deterministic) split for one dataset and one seed.

    80% of the edges are used for training, the remaining 20% for testing
    (Section 6).  Negatives -- for training the shared logistic head and for
    evaluation -- are drawn among pairs that are edges of *neither* split, so a
    held-out true edge is never presented as a negative example.
    """
    edges = [tuple(sorted(e)) for e in G.edges()]
    train_edges, test_edges = train_test_split(
        edges, test_size=TEST_SIZE, random_state=seed
    )

    G_train = G.copy()
    G_train.remove_edges_from(test_edges)

    rng = np.random.default_rng(seed)
    negatives = sample_non_edges(G, len(train_edges) + len(test_edges), rng)
    train_neg = negatives[: len(train_edges)]
    test_neg = negatives[len(train_edges):]

    return Split(
        dataset=dataset,
        seed=seed,
        G=G,
        G_train=G_train,
        train_edges=train_edges,
        test_edges=test_edges,
        train_neg=train_neg,
        test_neg=test_neg,
    )


def make_validation_split(split: Split, size: float) -> Split:
    """Hold out part of the training data to select hyper-parameters.

    A share ``size`` of the training edges become validation positives and the
    same number of training negatives become validation negatives; the returned
    split trains on the rest and "tests" on the validation pairs. Its
    ``G_train`` is the training graph without the validation edges, so that a
    model or a mitigation fitted on it never sees them. The test pairs of
    ``split`` are not used.
    """
    train_edges, val_edges = train_test_split(
        split.train_edges, test_size=size, random_state=split.seed
    )
    n_val = len(val_edges)
    G_inner = split.G_train.copy()
    G_inner.remove_edges_from(val_edges)
    return Split(
        dataset=split.dataset,
        seed=split.seed,
        G=split.G,
        G_train=G_inner,
        train_edges=train_edges,
        test_edges=val_edges,
        train_neg=split.train_neg[n_val:],
        test_neg=split.train_neg[:n_val],
    )


def split_dir(dataset: str, seed: int) -> Path:
    path = RESULTS_DIR / dataset / f"seed_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path
