"""k-hop fairness for graph link prediction.

Reference implementation for *Beyond Dyadic Fairness: Distance-Aware Bias in
Graph Link Prediction*.
"""

from . import config, datasets, evaluation, khop, metrics, splits  # noqa: F401

__all__ = ["config", "datasets", "evaluation", "khop", "metrics", "splits"]
