"""Dataset loaders.

Every loader returns a connected ``networkx.Graph`` whose nodes are relabelled
to ``0..n-1`` and carry a ``sensitive`` integer attribute.

Restricting each graph to its largest connected component is required by the
framework: :math:`d(v, v')` (Section 3, Notations) is only defined on a
connected graph.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import networkx as nx
import scipy.io
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from .config import DATA_DIR, FEATURE_DIM


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _largest_component(G: nx.Graph) -> nx.Graph:
    """Keep the largest connected component and relabel nodes to 0..n-1."""
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    G.remove_edges_from(nx.selfloop_edges(G))
    return nx.relabel_nodes(G, {old: i for i, old in enumerate(G.nodes())}, copy=True)


def _check(G: nx.Graph) -> nx.Graph:
    missing = [v for v, d in G.nodes(data=True) if "sensitive" not in d]
    if missing:
        raise ValueError(f"{len(missing)} nodes without a 'sensitive' attribute")
    for v, d in G.nodes(data=True):
        d["sensitive"] = int(d["sensitive"])
    return G


# --------------------------------------------------------------------------
# real-world graphs
# --------------------------------------------------------------------------
def load_polblogs() -> nx.Graph:
    """Political blogs, sensitive attribute = political affiliation [Adamic & Glance 2005]."""
    src = nx.read_gml(DATA_DIR / "polblogs" / "polblogs.gml")
    G = nx.Graph()
    G.add_nodes_from(
        (v, {"sensitive": d["value"]}) for v, d in src.nodes(data=True)
    )
    G.add_edges_from((u, v) for u, v in src.edges() if u != v)
    G.remove_nodes_from(list(nx.isolates(G)))
    return _check(_largest_component(G))


def load_pokec() -> nx.Graph:
    """Ego-network of Pokec-n (FairGNN release), sensitive attribute = region."""
    G = nx.read_graphml(DATA_DIR / "pokec_zn" / "pokec_n_289.graphml")
    G = nx.relabel_nodes(
        G, {v: int(v) for v in G.nodes if isinstance(v, str) and v.isdigit()}
    )
    return _check(_largest_component(G))


def load_facebook() -> nx.Graph:
    """Facebook ego-network 107, sensitive attribute = gender (feature 265)."""
    edges = np.loadtxt(DATA_DIR / "facebook" / "107.edges").astype(int)
    feats = np.loadtxt(DATA_DIR / "facebook" / "107.feat").astype(int)
    gender = dict(feats[:, [0, 265]].tolist())

    G = nx.Graph()
    G.add_edges_from(map(tuple, edges))
    nx.set_node_attributes(G, gender, name="sensitive")
    return _check(_largest_component(G))


def load_citeseer() -> nx.Graph:
    """Citeseer citation network, research areas binarised into two groups."""
    edges = pd.read_csv(
        DATA_DIR / "citeseer" / "citeseer.edges", header=None,
        names=["node1", "node2", "weight"],
    )
    labels = pd.read_csv(
        DATA_DIR / "citeseer" / "citeseer.node_labels", header=None,
        names=["node", "label"],
    )
    binarised = {1: 1, 2: 0, 3: 0, 4: 1, 5: 0, 6: 1}
    labels["sensitive"] = labels["label"].map(binarised)

    G = nx.Graph()
    G.add_edges_from(edges[["node1", "node2"]].itertuples(index=False, name=None))
    nx.set_node_attributes(
        G, dict(labels[["node", "sensitive"]].values.tolist()), "sensitive"
    )
    return _check(_largest_component(G))


def load_synthetic() -> nx.Graph:
    """Three-block stochastic block model with three sensitive values."""
    G = nx.stochastic_block_model(
        sizes=[150, 300, 500],
        p=[[0.05, 0.005, 0.002], [0.005, 0.05, 0.001], [0.002, 0.001, 0.05]],
        seed=13,
    )
    for _, d in G.nodes(data=True):
        d["sensitive"] = d.pop("block")
    return _check(_largest_component(G))


def load_deezer() -> nx.Graph:
    """Deezer Europe, sensitive attribute = the binary node label of the release."""
    mat = scipy.io.loadmat(DATA_DIR / "deezer" / "deezer-europe.mat")
    A, label = mat["A"], mat["label"]
    G = nx.from_scipy_sparse_array(sp.csr_matrix(A))
    labels = np.asarray(label).squeeze()
    nx.set_node_attributes(
        G, {i: int(labels[i]) for i in G.nodes()}, "sensitive"
    )
    return _check(_largest_component(G))


# --------------------------------------------------------------------------
# toy graphs of Appendix B
# --------------------------------------------------------------------------
def _toy_skeleton(n: int):
    """Two connected bridge nodes (blue = 0, red = 1) plus 4n peripheral slots."""
    G = nx.Graph()
    blue_bridge, red_bridge = 4 * n, 4 * n + 1
    G.add_edge(blue_bridge, red_bridge)
    G.nodes[blue_bridge]["sensitive"] = 0
    G.nodes[red_bridge]["sensitive"] = 1
    return G, blue_bridge, red_bridge


def toy_a(n: int = 20) -> nx.Graph:
    """n blue and n red nodes attached to each bridge node."""
    G, blue, red = _toy_skeleton(n)
    for i in range(n):
        for node, bridge, s in (
            (i, blue, 0), (n + i, red, 0), (2 * n + i, blue, 1), (3 * n + i, red, 1)
        ):
            G.add_edge(node, bridge)
            G.nodes[node]["sensitive"] = s
    return _check(G)


def toy_b(n: int = 20) -> nx.Graph:
    """Same nodes attached hierarchically according to the bridge-node colour."""
    G, blue, red = _toy_skeleton(n)
    for i in range(n):
        G.add_edge(i, blue)
        G.add_edge(n + i, i)
        G.add_edge(2 * n + i, red)
        G.add_edge(3 * n + i, 2 * n + i)
        G.nodes[i]["sensitive"] = 0
        G.nodes[n + i]["sensitive"] = 1
        G.nodes[2 * n + i]["sensitive"] = 1
        G.nodes[3 * n + i]["sensitive"] = 0
    return _check(G)


def toy_c(n: int = 10) -> nx.Graph:
    """n blue nodes on the blue bridge; n red, n blue then n red hierarchically
    on the red bridge."""
    G, blue, red = _toy_skeleton(n)
    for i in range(n):
        G.add_edge(i, blue)
        G.add_edge(n + i, red)
        G.add_edge(2 * n + i, n + i)
        G.add_edge(3 * n + i, 2 * n + i)
        G.nodes[i]["sensitive"] = 0
        G.nodes[n + i]["sensitive"] = 1
        G.nodes[2 * n + i]["sensitive"] = 0
        G.nodes[3 * n + i]["sensitive"] = 1
    return _check(G)


DATASETS = {
    "polblogs": load_polblogs,
    "facebook": load_facebook,
    "pokec": load_pokec,
    "citeseer": load_citeseer,
    "synthetic": load_synthetic,
    "deezer": load_deezer,
}

TOY_GRAPHS = {"a": toy_a, "b": toy_b, "c": toy_c}


def load(name: str) -> nx.Graph:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(DATASETS)}")
    return DATASETS[name]()


def sensitive_vector(G: nx.Graph) -> np.ndarray:
    """Sensitive attribute as an ``int`` array indexed by node id."""
    return np.array([G.nodes[v]["sensitive"] for v in sorted(G.nodes())], dtype=np.int64)


# --------------------------------------------------------------------------
# node features
# --------------------------------------------------------------------------
def structural_features(G: nx.Graph, dim: int = FEATURE_DIM) -> np.ndarray:
    """Deterministic structural node features: truncated SVD of the adjacency.

    The framework is deliberately structure-only (see the Limitations section),
    so no model is given access to real node attributes -- and, critically, none
    is given access to the sensitive attribute as an input feature.  Using a
    spectral embedding rather than random noise keeps the input informative and
    identical across every feature-consuming model (GCN, SAGE, EDITS, Graphair,
    UGE), which is what makes their AUCs comparable.
    """
    A = nx.adjacency_matrix(G, nodelist=sorted(G.nodes())).astype(np.float64)
    n = A.shape[0]
    dim = min(dim, n - 1)

    rng = np.random.default_rng(13)
    v0 = rng.normal(size=n)
    U, S, _ = svds(A, k=dim, v0=v0)
    order = np.argsort(-S)
    X = U[:, order] * np.sqrt(S[order])

    # Sign convention: svds signs are arbitrary, fix them for reproducibility.
    signs = np.sign(X[np.abs(X).argmax(axis=0), np.arange(X.shape[1])])
    signs[signs == 0] = 1.0
    X = X * signs

    scale = np.abs(X).max()
    return (X / scale if scale > 0 else X).astype(np.float32)
