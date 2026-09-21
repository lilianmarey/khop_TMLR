"""Link predictors.

Every model in the benchmark -- the three standard predictors here and the
seven fairness-aware baselines in :mod:`khopfair.baselines` -- follows the same
contract:

1. learn node embeddings from the *training* graph only;
2. feed the Hadamard product of node pairs to a shared logistic-regression
   head, trained on the split's positive and negative training edges;
3. score arbitrary node pairs through that head.

Only step 1 differs between methods, which is what makes their AUC and fairness
numbers comparable (Section 5).
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .config import EMBEDDING_DIM, GNN_EPOCHS, GNN_HIDDEN, GNN_LR
from .datasets import structural_features
from .khop import adjacency
from .splits import Split
from .walks import WalkEngine, embed_from_walks, uniform_weights


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EmbeddingPredictor:
    """Base class implementing the shared head and the shared scoring path."""

    name = "base"
    #: whether the method consumes node features (see structural-only protocol)
    uses_features = False

    def __init__(self, split: Split, seed: int = 13, device: torch.device | None = None):
        self.split = split
        self.seed = seed
        self.device = device or default_device()
        self.G_train = split.G_train
        self.n = split.n_nodes
        self.embeddings: np.ndarray | None = None
        self.head: LogisticRegression | None = None
        self.scaler: StandardScaler | None = None

    # -- to be implemented by subclasses ---------------------------------
    def embed(self) -> np.ndarray:
        raise NotImplementedError

    # -- shared machinery -------------------------------------------------
    def features(self) -> np.ndarray:
        """Structural node features, computed on the training graph only."""
        return structural_features(self.G_train)

    def fit(self) -> "EmbeddingPredictor":
        self.embeddings = np.asarray(self.embed(), dtype=np.float32)
        if self.embeddings.shape[0] != self.n:
            raise ValueError(
                f"{self.name}: expected {self.n} embeddings, "
                f"got {self.embeddings.shape[0]}"
            )
        self._fit_head()
        return self

    def _hadamard(self, pairs) -> np.ndarray:
        pairs = np.asarray(pairs, dtype=np.int64)
        return self.embeddings[pairs[:, 0]] * self.embeddings[pairs[:, 1]]

    def _fit_head(self) -> None:
        """Fit the shared head on standardised Hadamard features.

        Standardisation is what makes the head *scale-invariant*, and it is not
        cosmetic: the L2 penalty of the logistic regression is fixed, so without
        it a method whose embeddings happen to have small norms sees its
        coefficients shrunk towards zero and degenerates into a constant
        predictor -- which then scores a perfect 0 on every dyadic fairness
        metric while predicting nothing.  Graphair on Citeseer did exactly that
        (embedding norms ~0.1, Hadamard features ~1e-3, output a constant 0.5).
        With the features standardised, every method reaches the head on the
        same footing, whatever scale its encoder happens to produce.
        """
        pos = self._hadamard(self.split.train_edges)
        neg = self._hadamard(self.split.train_neg)
        X = np.vstack([pos, neg])
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]

        self.scaler = StandardScaler().fit(X)
        self.head = LogisticRegression(max_iter=1000, random_state=self.seed)
        self.head.fit(self.scaler.transform(X), y)

    def _folded_head(self) -> tuple[np.ndarray, float]:
        """The head's weights with standardisation folded in.

        ``sigmoid(((x - mean) / scale) @ w + b) == sigmoid(x @ w' + b')`` with
        ``w' = w / scale`` and ``b' = b - mean @ w'``, which keeps the GPU
        scoring path a single matrix product.
        """
        scale = np.where(self.scaler.scale_ == 0, 1.0, self.scaler.scale_)
        w = self.head.coef_[0] / scale
        b = float(self.head.intercept_[0] - self.scaler.mean_ @ w)
        return w, b

    def score_pairs(
        self, pairs, chunk_size: int = 1_000_000, logits: bool = False
    ) -> np.ndarray:
        """Edge probabilities for an array of node pairs, computed on GPU.

        With ``logits=True``, the head's pre-sigmoid outputs instead: float32
        probabilities saturate at 1 for confident pairs, logits keep them
        ordered.
        """
        pairs = np.asarray(pairs, dtype=np.int64)
        if pairs.size == 0:
            return np.zeros(0, dtype=np.float32)

        weights, intercept = self._folded_head()
        Z = torch.as_tensor(self.embeddings, device=self.device)
        w = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        b = torch.as_tensor(intercept, dtype=torch.float32, device=self.device)

        out = np.empty(pairs.shape[0], dtype=np.float32)
        for start in range(0, pairs.shape[0], chunk_size):
            block = torch.as_tensor(
                pairs[start: start + chunk_size], device=self.device
            )
            hadamard = Z[block[:, 0]] * Z[block[:, 1]]
            raw = hadamard @ w + b
            out[start: start + chunk_size] = (
                (raw if logits else torch.sigmoid(raw)).cpu().numpy()
            )
        return out

    def score_support(self, pairs) -> sp.csr_matrix:
        """Symmetric sparse score matrix restricted to ``pairs``.

        The metrics never need the dense ``n x n`` matrix: ``NF^(k)`` only reads
        k-hop pairs and AUC/SP/EO only read evaluation pairs.  Restricting the
        support to their union is what keeps the large graphs tractable.
        """
        pairs = np.asarray(pairs, dtype=np.int64)
        values = self.score_pairs(pairs)
        rows = np.r_[pairs[:, 0], pairs[:, 1]]
        cols = np.r_[pairs[:, 1], pairs[:, 0]]
        vals = np.r_[values, values]
        M = sp.coo_matrix((vals, (rows, cols)), shape=(self.n, self.n))
        return M.tocsr()


# --------------------------------------------------------------------------
# Node2Vec
# --------------------------------------------------------------------------
class Node2VecPredictor(EmbeddingPredictor):
    """Uniform random walks (p = q = 1) + skip-gram [Grover & Leskovec 2016]."""

    name = "N2V"

    def embed(self) -> np.ndarray:
        A = adjacency(self.G_train)
        engine = WalkEngine(uniform_weights(A))
        walks = engine.simulate(seed=self.seed)
        return embed_from_walks(walks, self.n, seed=self.seed)


# --------------------------------------------------------------------------
# GNN backbones
# --------------------------------------------------------------------------
class _GNN(nn.Module):
    def __init__(self, conv_cls, in_channels: int, hidden: int, out: int):
        super().__init__()
        self.conv1 = conv_cls(in_channels, hidden)
        self.conv2 = conv_cls(hidden, out)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)


class _GNNPredictor(EmbeddingPredictor):
    """Two-layer message-passing encoder trained with a BCE link-prediction loss."""

    conv_cls = None
    uses_features = True

    def extra_loss(self, z: torch.Tensor):
        """Additional term added to the link-prediction loss.

        Zero for the plain encoders; the fairness-aware variants that share this
        backbone (UGE) override it, so they differ from GCN by that term alone.
        """
        return 0.0

    def _edge_index(self) -> torch.Tensor:
        A = adjacency(self.G_train).tocoo()
        return torch.tensor(
            np.vstack([A.row, A.col]), dtype=torch.long, device=self.device
        )

    def embed(self) -> np.ndarray:
        from torch_geometric.nn import GCNConv, SAGEConv  # noqa: F401

        torch.manual_seed(self.seed)
        x = torch.as_tensor(self.features(), device=self.device)
        edge_index = self._edge_index()

        model = _GNN(self.conv_cls, x.shape[1], GNN_HIDDEN, EMBEDDING_DIM).to(
            self.device
        )
        optimiser = torch.optim.Adam(model.parameters(), lr=GNN_LR)

        pos = torch.as_tensor(
            np.asarray(self.split.train_edges), dtype=torch.long, device=self.device
        )
        neg = torch.as_tensor(
            np.asarray(self.split.train_neg), dtype=torch.long, device=self.device
        )
        src = torch.cat([pos[:, 0], neg[:, 0]])
        dst = torch.cat([pos[:, 1], neg[:, 1]])
        labels = torch.cat(
            [torch.ones(len(pos), device=self.device),
             torch.zeros(len(neg), device=self.device)]
        )

        self.losses = []
        model.train()
        for _ in range(GNN_EPOCHS):
            optimiser.zero_grad()
            z = model(x, edge_index)
            logits = (z[src] * z[dst]).sum(dim=1)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss = loss + self.extra_loss(z)
            loss.backward()
            optimiser.step()
            self.losses.append(float(loss))

        model.eval()
        with torch.no_grad():
            z = model(x, edge_index)
        return z.cpu().numpy()


class GCNPredictor(_GNNPredictor):
    """Graph convolutional network link predictor [Kipf & Welling 2016]."""

    name = "GCN"

    @property
    def conv_cls(self):
        from torch_geometric.nn import GCNConv

        return GCNConv


class SAGEPredictor(_GNNPredictor):
    """GraphSAGE link predictor [Hamilton et al. 2017]."""

    name = "SAGE"

    @property
    def conv_cls(self):
        from torch_geometric.nn import SAGEConv

        return SAGEConv


BASE_PREDICTORS = {
    "N2V": Node2VecPredictor,
    "GCN": GCNPredictor,
    "SAGE": SAGEPredictor,
}
