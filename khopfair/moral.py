"""MORAL (Mattos, Halder Lina & Silva, 2025), a prior post-processing method.

MORAL trains one link predictor per unordered pair of sensitive groups --
"decoupled", so no single model's utility is pulled down by having to serve
every group pair -- then merges their rankings at inference with a greedy,
exposure-aware interleaving that targets the group-pair distribution of the
real graph, minimizing NDKL (Normalized Discounted Cumulative KL-divergence)
prefix by prefix.

Adaptations to fit this codebase's shared protocol:

* Each decoupled predictor is a :class:`~khopfair.predictors.GCNPredictor`
  trained on the *full* training graph for message passing (so its receptive
  field is not crippled by only keeping one group pair's edges), but whose
  BCE loss and shared head only see positive/negative pairs of its own group
  pair -- the "decoupling" MORAL intends, without discarding graph structure
  the other baselines keep.
* The output is a full reordering of the candidate support, converted to a
  score in (0, 1] by its rank, so it plugs into the exact same AUC / SP / EO /
  NF^(k) pipeline as every other method. These scores are not on the scale of
  a predicted probability, so raw NF^(k) comparisons with other methods need
  the same rank transform applied to them.

The merge is the exact greedy minimization of KL(prefix || pi): only the
chosen type's term changes, so the next type is the argmin of
``(n+1) log(n+1) - n log n - log pi``, which takes O(number of types) per step.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import scipy.sparse as sp

from .predictors import EmbeddingPredictor, GCNPredictor
from .splits import Split


def _group_pair_type(sensitive: np.ndarray, u: np.ndarray, v: np.ndarray, groups: list[int]):
    """Unordered-group-pair label (as a sorted-tuple string) for each pair."""
    su, sv = sensitive[u], sensitive[v]
    lo = np.minimum(su, sv)
    hi = np.maximum(su, sv)
    return [f"{a}-{b}" for a, b in zip(lo, hi)]


def _restricted_split(split: Split, sensitive: np.ndarray, group_pair: tuple[int, int]) -> Split:
    """``split`` with train_edges/train_neg restricted to one group pair.

    ``G_train`` (used for message passing and structural features) is left
    untouched: only the supervision signal is decoupled, not the graph the
    encoder passes messages over.
    """
    s1, s2 = group_pair

    def keep(pairs):
        pairs = np.asarray(pairs)
        su, sv = sensitive[pairs[:, 0]], sensitive[pairs[:, 1]]
        lo, hi = np.minimum(su, sv), np.maximum(su, sv)
        mask = (lo == s1) & (hi == s2)
        kept = pairs[mask]
        return [tuple(p) for p in kept]

    return dataclasses.replace(
        split,
        train_edges=keep(split.train_edges),
        train_neg=keep(split.train_neg),
    )


class MORALPredictor(EmbeddingPredictor):
    """Decoupled group-pair predictors + greedy exposure-aware rank merge."""

    name = "MORAL"
    uses_features = True

    def __init__(self, split: Split, seed: int = 13, device=None):
        super().__init__(split, seed=seed, device=device)
        self.sensitive = None
        self.sub_models: dict[tuple[int, int], GCNPredictor] = {}
        self.target_pi: dict[tuple[int, int], float] = {}

    def embed(self) -> np.ndarray:
        raise NotImplementedError("MORAL scores pairs directly; it has no single embedding")

    def fit(self) -> "MORALPredictor":
        from .datasets import sensitive_vector

        self.sensitive = sensitive_vector_cached = sensitive_vector(self.split.G)
        groups = sorted(set(self.sensitive.tolist()))
        group_pairs = [(g1, g2) for i, g1 in enumerate(groups) for g2 in groups[i:]]

        type_of_train_edge = _group_pair_type(
            self.sensitive,
            np.asarray(self.split.train_edges)[:, 0],
            np.asarray(self.split.train_edges)[:, 1],
            groups,
        )
        counts = {gp: 0 for gp in group_pairs}
        for t in type_of_train_edge:
            s1, s2 = (int(x) for x in t.split("-"))
            counts[(s1, s2)] += 1
        total = sum(counts.values())
        self.target_pi = {gp: (c / total if total else 0.0) for gp, c in counts.items()}

        self.sub_models = {}
        for gp in group_pairs:
            if counts[gp] < 2:
                continue  # too little data to train a sub-model for this group pair
            sub_split = _restricted_split(self.split, self.sensitive, gp)
            if len(sub_split.train_edges) < 2 or len(sub_split.train_neg) < 2:
                continue
            self.sub_models[gp] = GCNPredictor(sub_split, seed=self.seed, device=self.device).fit()

        if not self.sub_models:
            raise RuntimeError("MORAL: no group pair had enough edges to train a sub-model")
        return self

    def _type_of(self, pairs: np.ndarray) -> list[tuple[int, int]]:
        su, sv = self.sensitive[pairs[:, 0]], self.sensitive[pairs[:, 1]]
        lo, hi = np.minimum(su, sv), np.maximum(su, sv)
        return list(zip(lo.tolist(), hi.tolist()))

    def score_pairs(self, pairs, chunk_size: int = 1_000_000, logits: bool = False) -> np.ndarray:
        pairs = np.asarray(pairs, dtype=np.int64)
        if pairs.size == 0:
            return np.zeros(0, dtype=np.float32)

        types = self._type_of(pairs)
        rank = self._exposure_aware_rank(pairs, types)
        n = len(pairs)
        # score reflects the final exposure-aware rank directly: within each
        # type the order already follows that sub-model's own raw score
        # (descending), set in _exposure_aware_rank.
        return ((n - rank + 1) / n).astype(np.float32)

    def _exposure_aware_rank(self, pairs: np.ndarray, types: list[tuple[int, int]]) -> np.ndarray:
        """Global rank (1 = first) from the greedy KL(prefix || pi) merge."""
        by_type: dict[tuple[int, int], list[int]] = {}
        for i, t in enumerate(types):
            by_type.setdefault(t, []).append(i)

        # sort each type's candidates by its own sub-model's score, descending
        for t, idx in by_type.items():
            model = self.sub_models.get(t, self.sub_models.get(max(self.target_pi, key=self.target_pi.get)))
            scores = model.score_pairs(pairs[idx])
            order = np.argsort(-scores)
            by_type[t] = [idx[o] for o in order]

        log_pi = {t: np.log(max(self.target_pi.get(t, 1e-9), 1e-9)) for t in by_type}
        cursors = {t: 0 for t in by_type}
        counts = {t: 0 for t in by_type}
        active = [t for t in by_type if by_type[t]]

        def step_cost(n: int) -> float:
            return (n + 1) * math.log(n + 1) - (n * math.log(n) if n else 0.0)

        rank = np.zeros(len(pairs), dtype=np.int64)
        position = 1
        while active:
            chosen = min(active, key=lambda t: step_cost(counts[t]) - log_pi[t])
            idx = by_type[chosen][cursors[chosen]]
            rank[idx] = position
            position += 1
            counts[chosen] += 1
            cursors[chosen] += 1
            if cursors[chosen] >= len(by_type[chosen]):
                active.remove(chosen)
        return rank

    def score_support(self, pairs) -> sp.csr_matrix:
        pairs = np.asarray(pairs, dtype=np.int64)
        values = self.score_pairs(pairs)
        rows = np.r_[pairs[:, 0], pairs[:, 1]]
        cols = np.r_[pairs[:, 1], pairs[:, 0]]
        vals = np.r_[values, values]
        M = sp.coo_matrix((vals, (rows, cols)), shape=(self.n, self.n))
        return M.tocsr()
