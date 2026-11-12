"""Mitigation strategies of Section 4.2.

* :class:`PostProcessor` minimises ``l_post^(k) = NF^(k)(P') + alpha ||U ⊙ A~^(k)||_F``
  by adjusting the predicted scores of pairs that are *exactly* k hops apart.
  Because supports of distinct orders are disjoint, several orders can be
  optimised jointly while keeping Property 3's independence.
* :class:`KHopRewirer` minimises the structural bias ``NB^(k)`` by greedy edge
  addition, using the differentiable k-hop construction of Equation 1.

Both operate on the *training* graph, so no test edge ever informs the
mitigation.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch
from tqdm import tqdm

from .config import LR, N_ITER, SOFTMAX_TAU
from .khop import khop_matrix_soft
from .metrics import fairness_gap_torch, group_exposure_torch


def _upper_triangle(A: sp.spmatrix) -> tuple[np.ndarray, np.ndarray]:
    coo = sp.coo_matrix(A)
    keep = coo.row < coo.col
    return coo.row[keep].astype(np.int64), coo.col[keep].astype(np.int64)


class PostProcessor:
    """Fairness post-processing of a score matrix, restricted to k-hop pairs."""

    def __init__(
        self,
        khop_matrices: dict[int, sp.spmatrix],
        target_ks: list[int],
        scores: sp.csr_matrix,
        sensitive: np.ndarray,
        weights: dict[int, float] | None = None,
        device: torch.device | None = None,
    ):
        scores = sp.csr_matrix(scores)
        pairs, values = {}, {}
        for k in target_ks:
            r, c = _upper_triangle(khop_matrices[k])
            pairs[k] = (r, c)
            values[k] = np.asarray(scores[r, c]).ravel()
        self._setup(pairs, values, sensitive, scores.shape[0], weights, device)

    @classmethod
    def from_pairs(
        cls,
        pairs: dict[int, tuple[np.ndarray, np.ndarray]],
        values: dict[int, np.ndarray],
        sensitive: np.ndarray,
        n_nodes: int,
        weights: dict[int, float] | None = None,
        device: torch.device | None = None,
    ) -> "PostProcessor":
        """Build directly from the k-hop pairs and their scores.

        Avoids materialising the sparse k-hop and score matrices, which on
        large graphs cost more memory than the optimisation itself.
        """
        processor = cls.__new__(cls)
        processor._setup(pairs, values, sensitive, n_nodes, weights, device)
        return processor

    def _setup(self, pairs, values_by_k, sensitive, n_nodes, weights, device) -> None:
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.target_ks = list(pairs)
        self.weights = weights or {k: 1.0 for k in self.target_ks}
        self.n = n_nodes

        groups = sorted(set(sensitive.tolist()))
        lookup = {s: i for i, s in enumerate(groups)}
        self.n_groups = len(groups)
        self.sensitive = torch.as_tensor(
            [lookup[s] for s in sensitive], dtype=torch.long, device=self.device
        )

        self.slices: dict[int, slice] = {}
        rows, cols, values = [], [], []
        cursor = 0
        for k in self.target_ks:
            r, c = pairs[k]
            rows.append(np.asarray(r, dtype=np.int64))
            cols.append(np.asarray(c, dtype=np.int64))
            values.append(np.clip(values_by_k[k], 0.0, 1.0))
            self.slices[k] = slice(cursor, cursor + len(r))
            cursor += len(r)

        self.rows = torch.as_tensor(np.concatenate(rows), device=self.device)
        self.cols = torch.as_tensor(np.concatenate(cols), device=self.device)
        initial = torch.as_tensor(
            np.concatenate(values), dtype=torch.float32, device=self.device
        )
        self.reference = initial.clone()
        self.values = initial.clone().requires_grad_(True)

    @property
    def n_pairs(self) -> int:
        return int(self.reference.numel())

    def _nf(self, k: int, values: torch.Tensor) -> torch.Tensor:
        sl = self.slices[k]
        phi = group_exposure_torch(
            self.rows[sl],
            self.cols[sl],
            values[sl],
            self.sensitive,
            self.n_groups,
            self.n,
        )
        return fairness_gap_torch(phi, tau=SOFTMAX_TAU)

    def loss(self, values: torch.Tensor, alpha: float) -> tuple[torch.Tensor, dict]:
        terms = {k: self._nf(k, values) for k in self.target_ks}
        regularisation = alpha * torch.norm(values - self.reference, p=2)
        total = sum(self.weights[k] * terms[k] for k in self.target_ks) + regularisation
        detail = {f"NF{k}": float(v) for k, v in terms.items()}
        detail["alpha_reg"] = float(regularisation)
        detail["loss"] = float(total)
        return total, detail

    def fit(
        self,
        n_iter: int = N_ITER,
        lr: float = LR,
        alpha: float = 0.0,
        progress: bool = False,
    ) -> "PostProcessor":
        optimiser = torch.optim.Adam([self.values], lr=lr)
        self.history: list[dict] = []
        best = float("inf")
        self.best_values = self.values.detach().clone()

        iterator = tqdm(range(n_iter), leave=False) if progress else range(n_iter)
        for _ in iterator:
            optimiser.zero_grad()
            total, detail = self.loss(self.values, alpha)
            # Keep the values this loss was measured on, before the step moves them.
            if detail["loss"] < best:
                best = detail["loss"]
                self.best_values = self.values.detach().clone()
            total.backward()
            optimiser.step()
            with torch.no_grad():
                self.values.clamp_(0.0, 1.0)

            self.history.append(detail)
        return self

    def apply(self, scores: sp.csr_matrix) -> sp.csr_matrix:
        """Return ``scores`` with the k-hop entries replaced by the fitted ones."""
        rows = self.rows.cpu().numpy()
        cols = self.cols.cpu().numpy()
        vals = self.best_values.cpu().numpy()

        both_rows = np.r_[rows, cols]
        both_cols = np.r_[cols, rows]
        both_vals = np.r_[vals, vals]
        shape = scores.shape

        replacement = sp.coo_matrix(
            (both_vals, (both_rows, both_cols)), shape=shape
        ).tocsr()
        support = sp.coo_matrix(
            (np.ones_like(both_vals), (both_rows, both_cols)), shape=shape
        ).tocsr()

        base = sp.csr_matrix(scores)
        untouched = base - base.multiply(support)
        return (untouched + replacement).tocsr()


class GroupOffsetPostProcessor(PostProcessor):
    """Low-capacity post-processing: one additive offset per (group, group)
    pair and target distance, instead of one free parameter per edge.

    ``PostProcessor`` has one free parameter per adjusted pair, so it cannot generalise to a
    k-hop pair it was not given -- its correction is exactly zero there by
    construction (confirmed empirically: ``experiments/
    run_postprocess_heldout.py``). This class instead learns, for each target
    order ``k`` and each unordered pair of groups ``(s, s')``, a single
    scalar ``U_{k,s,s'}`` added to the score of *every* pair of that type at
    that distance, so the correction applies unchanged to a pair outside the
    fitting set as long as its distance and group pair are the same -- the
    minimal structure that can generalise at all under this framework.
    """

    def _setup(self, pairs, values_by_k, sensitive, n_nodes, weights, device) -> None:
        super()._setup(pairs, values_by_k, sensitive, n_nodes, weights, device)
        self.group_rows = self.sensitive[self.rows]
        self.group_cols = self.sensitive[self.cols]
        # one symmetric offset per unordered (group, group) pair, per target k
        self.offset = torch.zeros(
            len(self.target_ks), self.n_groups, self.n_groups,
            device=self.device, requires_grad=True,
        )
        self._k_index = {k: i for i, k in enumerate(self.target_ks)}

    def _values_from_offset(self) -> torch.Tensor:
        sym = (self.offset + self.offset.transpose(1, 2)) / 2
        values = self.reference.clone()
        for k, sl in self.slices.items():
            i = self._k_index[k]
            values = values.clone()
            values[sl] = values[sl] + sym[i, self.group_rows[sl], self.group_cols[sl]]
        return torch.clamp(values, 0.0, 1.0)

    def fit(
        self,
        n_iter: int = N_ITER,
        lr: float = LR,
        alpha: float = 0.0,
        progress: bool = False,
    ) -> "GroupOffsetPostProcessor":
        optimiser = torch.optim.Adam([self.offset], lr=lr)
        self.history: list[dict] = []
        best = float("inf")
        self.best_values = self._values_from_offset().detach().clone()

        iterator = tqdm(range(n_iter), leave=False) if progress else range(n_iter)
        for _ in iterator:
            optimiser.zero_grad()
            values = self._values_from_offset()
            total, detail = self.loss(values, alpha)
            # Keep the values this loss was measured on, before the step moves them.
            if detail["loss"] < best:
                best = detail["loss"]
                self.best_values = values.detach().clone()
            total.backward()
            optimiser.step()

            self.history.append(detail)
        return self

    @property
    def n_free_parameters(self) -> int:
        """Number of scalars actually optimised (vs. :attr:`n_pairs` for the full-capacity model)."""
        n = self.n_groups * (self.n_groups + 1) // 2
        return len(self.target_ks) * n

    def apply_to_matrix(
        self, scores: sp.csr_matrix, khop_matrices: dict[int, sp.spmatrix]
    ) -> sp.csr_matrix:
        """Apply the learned group-level offsets to *every* pair of
        ``khop_matrices``, not only the ones ``fit`` saw.

        Unlike :meth:`PostProcessor.apply`, which only ever touches the
        exact pairs it was constructed from, this is what makes the offset
        correction actually generalise: a pair that was never part of the
        fitting set still gets ``U_{k, group(u), group(v)}`` added, as long
        as its distance ``k`` is one of ``self.target_ks``.
        """
        with torch.no_grad():
            offset = (self.offset + self.offset.transpose(1, 2)) / 2
            offset = offset.cpu().numpy()

        base = sp.csr_matrix(scores).tolil()
        for k in self.target_ks:
            i = self._k_index[k]
            coo = sp.coo_matrix(khop_matrices[k])
            keep = coo.row < coo.col
            r, c = coo.row[keep], coo.col[keep]
            if len(r) == 0:
                continue
            sensitive_np = self.sensitive.cpu().numpy()
            delta = offset[i, sensitive_np[r], sensitive_np[c]]
            current = np.asarray(sp.csr_matrix(base)[r, c]).ravel()
            new_vals = np.clip(current + delta, 0.0, 1.0)
            base[r, c] = new_vals
            base[c, r] = new_vals
        return base.tocsr()


class DyadicPostProcessor(PostProcessor):
    """Post-processing on statistical parity instead of k-hop fairness.

    Same parametrisation, same pairs and same fidelity term as
    :class:`PostProcessor`, but the fairness term is the dyadic gap
    ``|E[h | S = S'] - E[h | S != S']|`` over all the pairs being adjusted.
    It is the baseline that tells whether reducing k-hop disparities is more
    than reducing statistical parity.
    """

    def _setup(self, pairs, values_by_k, sensitive, n_nodes, weights, device) -> None:
        super()._setup(pairs, values_by_k, sensitive, n_nodes, weights, device)
        self.same_group = self.sensitive[self.rows] == self.sensitive[self.cols]
        if bool(self.same_group.all()) or not bool(self.same_group.any()):
            raise ValueError("statistical parity needs both intra- and inter-group pairs")

    def loss(self, values: torch.Tensor, alpha: float) -> tuple[torch.Tensor, dict]:
        gap = values[self.same_group].mean() - values[~self.same_group].mean()
        parity = torch.sqrt(gap * gap + 1e-12)
        regularisation = alpha * torch.norm(values - self.reference, p=2)
        total = parity + regularisation
        detail = {
            "SP": float(parity),
            "alpha_reg": float(regularisation),
            "loss": float(total),
        }
        return total, detail


class KHopRewirer:
    """Greedy edge addition that minimises ``NB^(k)`` (pre-processing).

    At each step the non-edge with the most negative gradient of ``NB^(k)`` is
    added, and kept only if it actually decreases the bias -- the procedure
    stops as soon as no such edge exists, which is the "did not identify edges
    that reduce bias" case reported in Figure 3.
    """

    def __init__(
        self,
        G: nx.Graph,
        k: int,
        sensitive: np.ndarray,
        device: torch.device | None = None,
    ):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.G = G
        self.k = k
        self.n = G.number_of_nodes()

        groups = sorted(set(sensitive.tolist()))
        lookup = {s: i for i, s in enumerate(groups)}
        self.n_groups = len(groups)
        self.sensitive = torch.as_tensor(
            [lookup[s] for s in sensitive], dtype=torch.long, device=self.device
        )
        self.group_masks = [
            (self.sensitive == g) for g in range(self.n_groups)
        ]

    def _bias(self, A: torch.Tensor) -> torch.Tensor:
        A_k = khop_matrix_soft(A, self.k)
        counts = torch.stack(
            [A_k[:, mask].sum(dim=1) for mask in self.group_masks], dim=1
        )
        degree = counts.sum(dim=1)
        keep = degree > 0
        f = counts[keep] / degree[keep].unsqueeze(1)
        s_of_node = self.sensitive[keep]

        phi = torch.stack(
            [
                f[s_of_node == g].mean(dim=0)
                if bool((s_of_node == g).any())
                else torch.zeros(self.n_groups, device=A.device)
                for g in range(self.n_groups)
            ]
        )
        gaps = torch.stack(
            [
                torch.abs(phi[s1, s] - phi[s2, s])
                for s1 in range(self.n_groups)
                for s2 in range(s1 + 1, self.n_groups)
                for s in range(self.n_groups)
            ]
        )
        return gaps.max()

    def add_edges(self, n_edges: int, progress: bool = False) -> list[tuple[int, int]]:
        A = torch.as_tensor(
            nx.adjacency_matrix(self.G, nodelist=sorted(self.G.nodes())).todense(),
            dtype=torch.float32,
            device=self.device,
        )
        A.requires_grad_(True)

        self.new_edges: list[tuple[int, int]] = []
        self.bias_trace: list[float] = []
        self.stop_reason = "completed"
        eye = torch.eye(self.n, dtype=torch.bool, device=self.device)

        iterator = tqdm(range(n_edges), leave=False) if progress else range(n_edges)
        for _ in iterator:
            bias = self._bias(A)
            self.bias_trace.append(float(bias))
            if float(bias) <= 1e-6:
                self.stop_reason = "zero bias"
                break

            if A.grad is not None:
                A.grad.zero_()
            bias.backward()

            with torch.no_grad():
                gradient = A.grad + A.grad.t()
                candidates = (A == 0) & ~eye
                gradient = gradient.masked_fill(~candidates, float("inf"))

                best = torch.argmin(gradient)
                if not torch.isfinite(gradient.flatten()[best]) or gradient.flatten()[best] >= 0:
                    self.stop_reason = "no improving edge"
                    break

                i, j = int(best // self.n), int(best % self.n)
                A[i, j] = 1.0
                A[j, i] = 1.0

            if float(self._bias(A)) >= float(bias):
                with torch.no_grad():
                    A[i, j] = 0.0
                    A[j, i] = 0.0
                self.stop_reason = "no improving edge"
                break

            self.new_edges.append((i, j))

        return self.new_edges
