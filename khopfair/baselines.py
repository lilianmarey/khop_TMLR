"""Fairness-aware link-prediction baselines.

All seven baselines subclass :class:`~khopfair.predictors.EmbeddingPredictor`,
so they share the training split, the negative samples, the embedding
dimension, the logistic-regression head and the scoring path with the standard
predictors.  Only the way node embeddings are obtained differs.

Two families:

* *walk-reweighting* methods (FairWalk, CrossWalk) are reimplemented on the
  shared walk engine -- they are, by construction, Node2Vec with different
  transition probabilities, so sharing the engine isolates the fairness
  mechanism;
* *representation-learning* methods (DeBayes, UGE, EDITS, FairMILE, Graphair)
  drive the authors' own code under ``vendor/``.

No method receives the sensitive attribute as an input feature: the sensitive
attribute is only used by the fairness mechanism itself.
"""

from __future__ import annotations

import contextlib
import os
from collections import Counter

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from . import _vendor
from .config import EMBEDDING_DIM, RESULTS_DIR, VENDOR_DIR, WALKS_PER_NODE
from .datasets import sensitive_vector
from .khop import adjacency
from .predictors import EmbeddingPredictor, _GNNPredictor
from .walks import WalkEngine, embed_from_walks, uniform_weights


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _sensitive_of(G: nx.Graph) -> np.ndarray:
    return sensitive_vector(G)


def _group_index(sensitive: np.ndarray) -> tuple[np.ndarray, list[int]]:
    groups = sorted(set(sensitive.tolist()))
    lookup = {s: i for i, s in enumerate(groups)}
    return np.array([lookup[s] for s in sensitive], dtype=np.int64), groups


@contextlib.contextmanager
def working_directory(path):
    """Run a block from ``path``.

    Two of the vendored implementations resolve scratch paths relative to the
    working directory (FairMILE shells out to a random-walk binary, Graphair
    checkpoints to ``./checkpoint``), so they are run from a directory where
    those paths exist instead of being patched.
    """
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


# --------------------------------------------------------------------------
# FairWalk
# --------------------------------------------------------------------------
class FairWalkBaseline(EmbeddingPredictor):
    """FairWalk [Rahman et al. 2019].

    Each sensitive group present in a node's neighbourhood receives the same
    total transition mass, split uniformly inside the group.
    """

    name = "FairWalk"

    def transition_weights(self) -> sp.csr_matrix:
        A = adjacency(self.G_train).tolil()
        sensitive = _sensitive_of(self.G_train)
        rows, cols, values = [], [], []

        for u in range(self.n):
            neighbours = A.rows[u]
            if not neighbours:
                continue
            counts = Counter(sensitive[v] for v in neighbours)
            n_groups = len(counts)
            for v in neighbours:
                rows.append(u)
                cols.append(v)
                values.append(1.0 / (n_groups * counts[sensitive[v]]))

        return sp.csr_matrix(
            (values, (rows, cols)), shape=(self.n, self.n), dtype=np.float64
        )

    def embed(self) -> np.ndarray:
        engine = WalkEngine(self.transition_weights())
        walks = engine.simulate(seed=self.seed)
        return embed_from_walks(walks, self.n, seed=self.seed)


# --------------------------------------------------------------------------
# CrossWalk
# --------------------------------------------------------------------------
class CrossWalkBaseline(FairWalkBaseline):
    """CrossWalk [Khajehnejad et al. 2022].

    Transition probabilities are biased towards nodes close to a group
    boundary, measured by the *colorfulness* ``m(v)``: the share of nodes of a
    different group visited by short random walks started at ``v``.

    Faithful port of the reference implementation (Equations 2-4 of the paper),
    with the dgl dependency replaced by the shared walk engine.
    """

    name = "CrossWalk"

    alpha = 0.5
    p = 1.0
    colorfulness_walk_length = 5
    colorfulness_walks_per_node = 1000

    def colorfulness(self) -> np.ndarray:
        """``m(v)`` estimated by ``r`` uniform walks of length ``d`` per node."""
        engine = WalkEngine(uniform_weights(adjacency(self.G_train)))
        sensitive = _sensitive_of(self.G_train)
        rng = np.random.default_rng(self.seed)

        values = np.zeros(self.n, dtype=np.float64)
        chunk = max(1, 200_000 // self.colorfulness_walks_per_node)

        for start in range(0, self.n, chunk):
            nodes = np.arange(start, min(start + chunk, self.n))
            starts = np.repeat(nodes, self.colorfulness_walks_per_node)

            walks = np.empty(
                (starts.shape[0], self.colorfulness_walk_length + 1), dtype=np.int64
            )
            walks[:, 0] = starts
            for t in range(self.colorfulness_walk_length):
                walks[:, t + 1] = engine._step(walks[:, t], rng)

            visited = sensitive[walks].reshape(len(nodes), -1)
            different = visited != sensitive[nodes][:, None]
            values[nodes] = different.mean(axis=1)

        return values

    def transition_weights(self) -> sp.csr_matrix:
        A = adjacency(self.G_train).tolil()
        sensitive = _sensitive_of(self.G_train)
        m = self.colorfulness()
        rows, cols, values = [], [], []

        for u in range(self.n):
            neighbours = np.array(A.rows[u], dtype=np.int64)
            if neighbours.size == 0:
                continue

            source_group = sensitive[u]
            neighbour_groups = sensitive[neighbours]
            same_group = neighbours[neighbour_groups == source_group]
            other_groups = np.unique(neighbour_groups[neighbour_groups != source_group])
            n_other = len(other_groups)

            for group in np.unique(neighbour_groups):
                members = neighbours[neighbour_groups == group]
                boundary = m[members] ** self.p
                normaliser = boundary.sum()
                # Equation 2a / 2b: fall back on uniform mass inside the group
                # when every neighbour has zero colorfulness.
                share = (
                    boundary / normaliser
                    if normaliser > 0
                    else np.full(len(members), 1.0 / len(members))
                )

                for v, weight in zip(members, share):
                    if group == source_group:
                        # Equation 3a if other groups are present, else 4a
                        value = (
                            (1 - self.alpha) * weight
                            if len(members) < len(neighbours)
                            else weight
                        )
                    else:
                        # Equation 3b if a same-group neighbour exists, else 4b
                        value = (
                            self.alpha * weight / n_other
                            if len(same_group) > 0
                            else weight / n_other
                        )
                    rows.append(u)
                    cols.append(int(v))
                    values.append(float(value))

        return sp.csr_matrix(
            (values, (rows, cols)), shape=(self.n, self.n), dtype=np.float64
        )


# --------------------------------------------------------------------------
# DeBayes
# --------------------------------------------------------------------------
class DeBayesBaseline(EmbeddingPredictor):
    """DeBayes [Buyl & De Bie 2020]: CNE embeddings under a biased prior."""

    name = "DeBayes"

    s1 = 1
    s2 = 2

    def embed(self) -> np.ndarray:
        _vendor.ensure_path()
        from DeBayes.debayes import DeBayes

        model = DeBayes(
            dimension=EMBEDDING_DIM,
            s1=self.s1,
            s2=self.s2,
            sensitive_attributes="sensitive",
        )
        model.fit(
            train_data=[tuple(e) for e in self.split.train_edges],
            attributes={v: dict(d) for v, d in self.G_train.nodes(data=True)},
        )
        return np.asarray(model.get_embeddings(list(range(self.n))))


# --------------------------------------------------------------------------
# UGE
# --------------------------------------------------------------------------
class UGEBaseline(_GNNPredictor):
    """UGE-R [Wang et al. 2022]: regularisation-based unbiased graph embedding.

    The regulariser pushes the mean score between two sensitive groups towards
    the mean score obtained when the sensitive attribute is marginalised out.
    With a single sensitive attribute the "unbiased" reference is the whole
    node set -- passing the sensitive attribute itself as the non-sensitive
    grouping, as the original call did, makes every squared difference exactly
    zero and silently turns the method into a plain embedding model.

    Two adaptations to the shared protocol, both needed for the method to do
    anything at all:

    * **Backbone.** It rides on the same GCN encoder as :class:`GCNPredictor`,
      so the only difference between the two is the regulariser. The reference
      free embedding table is purely transductive and stays at AUC 0.54 on
      Citeseer even with the regulariser switched off. GCN is one of the
      backbones the UGE paper itself supports.
    * **Coordinate-wise constraint.** UGE scores pairs with a dot product, so
      its regulariser equalises the group means of ``z_u . z_v``. The shared
      head instead weighs every coordinate of ``z_u * z_v`` separately, and
      equalising the sum does not equalise a weighted sum: with the scalar
      constraint driven to 1e-7, SP after the head barely moves. Constraining
      each coordinate makes the group means of *any* linear head equal. It is
      the reference term read as a vector rather than summed.

    Group means of pairwise products factorise, ``mean_{u in a, v in b}
    z_u * z_v = mu_a * mu_b``, so the expectation is computed exactly over all
    group pairs instead of by sampling.
    """

    name = "UGE"

    #: Largest weight of the grid {1, 10, 100, 1e3, 1e4} for which no dataset
    #: drops to chance-level AUC (seed 0; at 100, Synthetic falls to 0.505).
    #: The authors' default (0.1) does not transfer: it scales a dot-product
    #: term under a different normalisation.
    reg_weight = 10.0
    #: "coordinate" constrains every dimension of the Hadamard product (default,
    #: see above); "scalar" is the reference formulation on the dot product.
    mode = "coordinate"

    @property
    def conv_cls(self):
        from torch_geometric.nn import GCNConv

        return GCNConv

    def extra_loss(self, z: torch.Tensor):
        if not hasattr(self, "_members"):
            codes, groups = _group_index(_sensitive_of(self.G_train))
            self._members = [
                torch.as_tensor(np.flatnonzero(codes == g), device=z.device)
                for g in range(len(groups))
            ]

        means = torch.stack([z[m].mean(dim=0) for m in self._members])  # [G, d]
        overall = z.mean(dim=0)                                          # [d]
        pair = means[:, None, :] * means[None, :, :]                     # [G, G, d]
        reference = overall * overall                                    # [d]

        if self.mode == "scalar":
            regulariser = (pair.sum(dim=-1) - reference.sum()).pow(2).mean()
        else:
            regulariser = (pair - reference).pow(2).sum(dim=-1).mean()
        return self.reg_weight * regulariser


# --------------------------------------------------------------------------
# EDITS
# --------------------------------------------------------------------------
class EDITSBaseline(EmbeddingPredictor):
    """EDITS [Dong et al. 2022]: debiasing of the attributed graph itself.

    EDITS is given the same structural features as GCN and SAGE.  Feeding it
    the sensitive attribute as a node feature -- as is tempting, since EDITS
    debiases features -- makes the comparison meaningless: the encoder then has
    direct access to the attribute every other model is denied.
    """

    name = "EDITS"
    uses_features = True

    epochs = 200
    lr = 0.01

    def embed(self) -> np.ndarray:
        _vendor.ensure_path()
        from EDITS.model import EDITS_LP

        torch.manual_seed(self.seed)
        # The reference implementation allocates several tensors on CPU
        # unconditionally; it also works on dense n x n matrices, so the graphs
        # of this benchmark run comfortably on CPU.
        device = torch.device("cpu")

        X = torch.as_tensor(self.features(), dtype=torch.float32, device=device)
        sensitive = torch.as_tensor(
            _sensitive_of(self.G_train).astype(np.float32), device=device
        ).unsqueeze(1)
        A = torch.as_tensor(
            adjacency(self.G_train).todense(), dtype=torch.float32, device=device
        )

        class Args:
            lr = self.lr
            weight_decay = 1e-4

        model = EDITS_LP(
            Args(),
            nfeat=X.shape[1],
            node_num=self.n,
            nclass=len(set(_sensitive_of(self.G_train).tolist())),
            nfeat_out=EMBEDDING_DIM,
            adj_lambda=0.1,
            layer_threshold=2,
            dropout=0.2,
        ).to(device)
        model.adj_renew.fit(A, lr=self.lr)
        optimiser = torch.optim.Adam(model.parameters(), lr=self.lr)

        pos = torch.as_tensor(
            np.asarray(self.split.train_edges), dtype=torch.long, device=device
        )
        neg = torch.as_tensor(
            np.asarray(self.split.train_neg), dtype=torch.long, device=device
        )
        labels = torch.cat(
            [torch.ones(len(pos), device=device), torch.zeros(len(neg), device=device)]
        )

        for epoch in range(self.epochs):
            model.train()
            model.optimize(A, X, list(range(self.n)), sensitive, epoch, self.lr)
            optimiser.zero_grad()
            z = model.forward(A, X)[-1]
            logits = torch.cat(
                [
                    (z[pos[:, 0]] * z[pos[:, 1]]).sum(dim=-1),
                    (z[neg[:, 0]] * z[neg[:, 1]]).sum(dim=-1),
                ]
            )
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            optimiser.step()

        model.eval()
        with torch.no_grad():
            return model.forward(A, X)[-1].cpu().numpy()


# --------------------------------------------------------------------------
# FairMILE
# --------------------------------------------------------------------------
class FairMILEBaseline(EmbeddingPredictor):
    """FairMILE [He et al. 2023]: fairness-aware multi-level embedding.

    ``sens_dim`` is the number of distinct sensitive values, so the method also
    applies to graphs with more than two groups (the Synthetic benchmark).
    """

    name = "FairMILE"

    coarsen_level = 2
    epochs = 200
    #: weight of the fairness loss in the refinement
    lambda_fl = 0.5

    def embed(self) -> np.ndarray:
        _vendor.ensure_path()
        import multiprocessing

        import tensorflow as tf
        from FairMILE.config import Config
        from FairMILE.embed import multilevel_embed
        from FairMILE.graph import Graph
        from FairMILE.main import (
            select_base_embed,
            select_coarse_method,
            select_refine_model,
            sync_config_args,
        )

        codes, groups = _group_index(_sensitive_of(self.G_train))
        node_num = self.n

        A = adjacency(self.G_train).tocsr()
        adj_list = A.indices.astype(np.int32)
        adj_idx = A.indptr.astype(np.int32)
        edge_num = len(adj_list)

        graph = Graph(
            node_num=node_num,
            edge_num=edge_num,
            sens_num=1,
            sens_dim=len(groups),
            attr_range=[0, len(groups)],
        )
        graph.adj_list = adj_list
        graph.adj_idx = adj_idx
        graph.adj_wgt[:] = 1.0
        graph.node_wgt[:] = 1.0
        graph.degree = np.asarray(np.diff(adj_idx), dtype=np.float32)

        attr_dist = np.zeros((node_num, len(groups)), dtype=np.float32)
        attr_dist[np.arange(node_num), codes] = 1.0
        graph.attr_dist = attr_dist
        graph.norm_attr_dist = attr_dist.copy()

        seed = self.seed
        embed_dim = EMBEDDING_DIM
        coarsen_level = self.coarsen_level
        epochs = self.epochs

        class Args:
            seed = None
            data = None
            embed_dim = None
            coarsen_level = None
            coarse_type = "fair"
            coarse_fair_func = "kl_dvg"
            wgt_merge = 0.5
            basic_embed = "fairwalk"
            workers = max(1, multiprocessing.cpu_count() // 2)
            refine_type = "new"
            attr_sim = "kl_dvg"
            fair_threshold = 0.5
            double_base = None
            epoch = None
            learning_rate = 0.001
            self_weight = 0.05
            lambda_fl = 0.5
            lambda_fl2 = 0
            baseline = False
            only_eval = False

        args = Args()
        args.seed = seed
        args.embed_dim = embed_dim
        args.coarsen_level = coarsen_level
        args.epoch = epochs
        args.lambda_fl = self.lambda_fl

        np.random.seed(seed)
        tf.random.set_seed(seed)

        ctrl = Config()
        sync_config_args(ctrl, args, graph)

        # The bundled FairWalk helper writes its edge list to a path relative
        # to the working directory, so run the embedding from vendor/.
        scratch = VENDOR_DIR / "FairMILE" / "base_embed_methods" / "FairWalk" / "tmp"
        scratch.mkdir(parents=True, exist_ok=True)

        with working_directory(VENDOR_DIR):
            embeddings = multilevel_embed(
                ctrl,
                graph,
                select_coarse_method(ctrl),
                select_base_embed(ctrl),
                select_refine_model(ctrl),
            )
        return np.asarray(embeddings)


# --------------------------------------------------------------------------
# Graphair
# --------------------------------------------------------------------------
class GraphairBaseline(EmbeddingPredictor):
    """Graphair [Ling et al. 2023]: learned fair graph augmentations.

    The full-batch trainer (``fit_whole``) is used: the benchmark graphs have a
    few thousand nodes, for which the GraphSAINT mini-batch path is both slower
    and noisier.
    """

    name = "Graphair"
    uses_features = True

    epochs = 500
    warmup = 50
    lr = 1e-4
    weight_decay = 1e-5
    #: weight of the adversarial term (``alpha`` of the reference implementation)
    adversary_weight = 0.1

    def embed(self) -> np.ndarray:
        _vendor.ensure_path()
        from dig.fairgraph.method.Graphair import (
            GCN,
            Classifier,
            GCN_Body,
            aug_module,
            graphair,
        )

        if self.device.type != "cuda":
            raise RuntimeError("Graphair's reference implementation requires a GPU")

        torch.manual_seed(self.seed)
        X = torch.as_tensor(self.features(), dtype=torch.float32, device=self.device)
        sensitive = torch.as_tensor(
            _sensitive_of(self.G_train).astype(np.float32), device=self.device
        )
        adj = sp.coo_matrix(adjacency(self.G_train), dtype=np.float64)

        aug = aug_module(X, n_hidden=64, temperature=1).to(self.device)
        encoder = GCN_Body(
            in_feats=X.shape[1], n_hidden=64, out_feats=EMBEDDING_DIM,
            dropout=0.1, nlayer=2,
        ).to(self.device)
        sens_model = GCN(
            in_feats=X.shape[1], n_hidden=64, out_feats=64, nclass=1
        ).to(self.device)
        classifier = Classifier(input_dim=EMBEDDING_DIM, hidden_dim=128)

        model = graphair(
            aug_model=aug,
            f_encoder=encoder,
            sens_model=sens_model,
            classifier_model=classifier,
            lr=self.lr,
            weight_decay=self.weight_decay,
            alpha=self.adversary_weight,
            dataset=self.split.dataset,
            # the contrastive projection head must match the encoder output,
            # which the shared protocol fixes at EMBEDDING_DIM
            num_hidden=EMBEDDING_DIM,
            num_proj_hidden=EMBEDDING_DIM,
        ).to(self.device)

        scratch = RESULTS_DIR / "_scratch"
        (scratch / "checkpoint").mkdir(parents=True, exist_ok=True)
        with working_directory(scratch):
            model.fit_whole(
                epochs=self.epochs,
                adj=adj,
                x=X,
                sens=sensitive,
                idx_sens=torch.arange(self.n, device=self.device),
                warmup=self.warmup,
                adv_epoches=1,
            )

        model.eval()
        with torch.no_grad():
            return model.forward(adj, X).cpu().numpy()


FAIRNESS_BASELINES = {
    "FairWalk": FairWalkBaseline,
    "CrossWalk": CrossWalkBaseline,
    "DeBayes": DeBayesBaseline,
    "UGE": UGEBaseline,
    "EDITS": EDITSBaseline,
    "FairMILE": FairMILEBaseline,
    "Graphair": GraphairBaseline,
}
