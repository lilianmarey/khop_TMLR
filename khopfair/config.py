"""Global configuration: paths, protocol constants, dataset declarations.

Everything that the paper fixes as an experimental constant lives here, so that
no experiment script hard-codes a hyper-parameter.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures" / "out"
VENDOR_DIR = ROOT / "vendor"

# --- Evaluation protocol (Section 6) ------------------------------------
TEST_SIZE = 0.2
N_SEEDS = 10
SEEDS = list(range(N_SEEDS))

# --- Shared model protocol ----------------------------------------------
# Every predictor and every fairness-aware baseline produces node embeddings of
# this dimension, which are then fed to the *same* logistic-regression head on
# Hadamard products of node pairs (Section 5, "ensuring identical training
# conditions").
EMBEDDING_DIM = 32
# Feature-consuming models (GCN, SAGE, EDITS, Graphair, UGE) receive the same
# deterministic structural features: see khopfair.datasets.structural_features.
FEATURE_DIM = 32

# Random-walk backbone shared by Node2Vec, FairWalk and CrossWalk.
WALK_LENGTH = 32
WALKS_PER_NODE = 16
WALK_WINDOW = 10
WALK_EPOCHS = 5

# GNN backbone shared by GCN, SAGE (and the UGE regulariser).
GNN_HIDDEN = 32
GNN_EPOCHS = 200
GNN_LR = 0.01

# --- Mitigation (Section 4.2) -------------------------------------------
LR = 0.01
N_ITER = 500
ALPHA_GRID = [10 ** (-i) for i in [6, 5, 4, 3, 2]]
# Fig. 3 caption: "minimization via 100 edge addition".
N_REWIRING_EDGES = 100
# Smoothing temperature of the max in NF, for the differentiable losses.
SOFTMAX_TAU = 1e-4

# Selection of alpha on the grid (RQ3): maximise 2 * relative AUC variation
# minus relative NF variation, as in the original study.
ALPHA_CRITERION_PERF_WEIGHT = 2.0
#: Fraction of the training edges (and of the training negatives) held out to
#: select alpha: the test pairs are never used for model selection.
VALIDATION_SIZE = 0.1
#: Smallest distance at which predictions are mitigated. Pairs at distance 1 in
#: the training graph are existing edges: a recommender never proposes them,
#: and adjusting their scores changes no recommendation. Distance 1 stays in the
#: diagnosis (Figures 2 and 3), not in the mitigation, whose target hops and
#: aggregated objective only cover k >= MITIGATION_MIN_K.
MITIGATION_MIN_K = 2
#: Hits@K cut-offs, OGB protocol on the shared test negatives.
HITS_KS = [20, 50, 100]


def mitigation_orders(ks) -> list[int]:
    """The orders of ``ks`` that the mitigation acts on (``K`` without ``k = 1``)."""
    return [int(k) for k in ks if int(k) >= MITIGATION_MIN_K]


# --- Datasets ------------------------------------------------------------
# Datasets used for the main experiments (Sections 6.1 and 6.2).
MAIN_DATASETS = ["polblogs", "facebook", "pokec", "citeseer", "synthetic"]
# Large graph used only for the scalability study (Section "Scalability").
SCALABILITY_DATASETS = MAIN_DATASETS + ["deezer"]

# Base link predictors that post-processing is applied on.
BASE_MODELS = ["N2V", "GCN", "SAGE"]
# Fairness-aware baselines compared against (Section 5).
#
# DeBayes is by far the slowest (its CNE solver scales roughly as n^3: ~2 min on
# Facebook, tens of minutes on Pokec) and runs on CPU only. To drop a baseline
# from every run and every figure, move it to DISABLED_BASELINES.
DISABLED_BASELINES: list[str] = []

FAIRNESS_BASELINES = [
    "FairWalk",
    "DeBayes",
    "CrossWalk",
    "UGE",
    "EDITS",
    "FairMILE",
    "Graphair",
]
ALL_MODELS = BASE_MODELS + FAIRNESS_BASELINES

# Base model used for the aggregated-NF table (Table 1) and the dyadic-effect
# table (Table 2).
#: Base predictor reported against the baselines in Table 2 (aggregated NF~).
#: GCN is the most accurate standard predictor on most graphs, so its
#: post-processed version gives the best AUC / k-hop fairness trade-off.
WEIGHTED_TARGET_MODEL = "GCN"
#: Base predictors post-processed on NF~ (all three are reported in Appendix D).
WEIGHTED_MODELS = ["N2V", "GCN", "SAGE"]
DYADIC_TABLE_MODEL = "GCN"
# Dataset/model shown in the alpha sensitivity figure (Fig. 5).
ALPHA_FIGURE = ("polblogs", "N2V")

# Fraction of nodes that must have a non-empty k-hop neighbourhood for k to be
# a "meaningful neighbourhood order" (Section 5, Datasets).
K_COVERAGE_THRESHOLD = 0.5
# Upper bound on the search for K, per dataset.
#
# Citeseer's largest component has diameter 28, so the coverage rule alone
# would give K = 1..19 there, which makes Figure 2 unreadable while NB^(k)
# fluctuates without a clear trend beyond k = 6. K is capped at 6 for
# readability. Deezer (28k nodes), used only in the scalability study, is
# capped at 3: beyond, the level-by-level construction of the k-hop matrices
# no longer fits in memory (Section 5.1).
K_MAX_OVERRIDE = {"citeseer": 6, "deezer": 3}
K_MAX_SEARCH = 15
# Number of target hops retained per dataset: the three most structurally
# biased orders of K with k >= MITIGATION_MIN_K (Section 5.1).
N_TARGET_HOPS = 3

MARKERS = {
    "N2V": "o",
    "GCN": "s",
    "SAGE": "p",
    "FairWalk": "^",
    "DeBayes": "v",
    "CrossWalk": "<",
    "UGE": ">",
    "EDITS": "D",
    "FairMILE": "X",
    "Graphair": "H",
    "post-processing": "o",
}
