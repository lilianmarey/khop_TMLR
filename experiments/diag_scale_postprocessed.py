"""Score scale and per-group utility of the post-processed GCN (Section 6.4).

``NF`` shrinks when scores shrink, so a low gap could come from degrading every
score. This script recomputes GCN post-processed on NF~ and on SP at the alpha
chosen on validation, and records per order the raw and scale-free gaps and the
mean score, then the AUC restricted to the test pairs touching each group.

Outputs ``results/scale_postprocessed.csv`` and ``results/auc_by_group.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures"))

import _load  # noqa: E402
from _common import (  # noqa: E402
    RESULTS_DIR,
    datasets,
    full_graph_structure,
    load_scores,
    loss_weights,
    splits,
    target_hops,
    train_graph_structure,
)

from khopfair import metrics  # noqa: E402
from khopfair.config import LR, MAIN_DATASETS, N_ITER, SEEDS, mitigation_orders  # noqa: E402
from khopfair.mitigation import DyadicPostProcessor, PostProcessor  # noqa: E402

MODEL = "GCN"


def validated_alpha(method: str, dataset: str, seed: int) -> float:
    frame = _load.chosen_alpha(method, [dataset], [seed])
    return float(frame[(frame["model"] == MODEL) & (frame["seed"] == seed)]["alpha"].iloc[0])


def auc_on_group(split, scores, sensitive, group) -> float:
    def touching(pairs):
        return [p for p in pairs if group in (sensitive[p[0]], sensitive[p[1]])]

    return metrics.auc(touching(split.test_edges), touching(split.test_neg), scores)


def run(dataset: str, seeds: list[int]) -> tuple[list[dict], list[dict]]:
    K = target_hops(dataset)["K"]
    orders = mitigation_orders(K)
    G = datasets.load(dataset)
    _, full = full_graph_structure(dataset, G)
    sensitive = datasets.sensitive_vector(G)
    groups = sorted(set(sensitive.tolist()))
    scale, utility = [], []
    for seed in seeds:
        split = splits.make_split(dataset, G, seed)
        train = train_graph_structure(dataset, seed, split.G_train, max(K))
        weights = loss_weights(train, orders, sensitive)
        base = load_scores(dataset, seed, MODEL)
        nf_post = PostProcessor(train, orders, base, sensitive, weights=weights).fit(
            n_iter=N_ITER, lr=LR, alpha=validated_alpha("aggregated", dataset, seed)
        ).apply(base)
        sp_post = DyadicPostProcessor(train, orders, base, sensitive)
        sp_post.fit(n_iter=N_ITER, lr=LR, alpha=validated_alpha("dyadic", dataset, seed))
        sp_post = sp_post.apply(base)
        for name, scores in (("GCN", base), ("GCN-SP", sp_post), ("GCN-NF", nf_post)):
            for k in orders:
                raw = metrics.neighborhood_fairness(full[k], sensitive, scores, groups)
                mean = metrics.mean_score_at_distance(full[k], scores)
                scale.append(
                    {
                        "dataset": dataset, "seed": seed, "model": name, "k": k, "NF": raw,
                        "mean_score": mean, "NF_sf": raw / mean if mean > 0 else np.nan,
                        "NF_comp": metrics.neighborhood_fairness_composition(full[k], sensitive, scores, groups),
                    }
                )
            for group in groups:
                utility.append(
                    {
                        "dataset": dataset, "seed": seed, "model": name, "group": group,
                        "group_size": int((sensitive == group).sum()),
                        "AUC": auc_on_group(split, scores, sensitive, group),
                    }
                )
        print(f"{dataset} seed={seed}", flush=True)
    return scale, utility


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    args = parser.parse_args()
    scale, utility = [], []
    for dataset in args.datasets:
        by_order, by_group = run(dataset, args.seeds)
        scale += by_order
        utility += by_group
    pd.DataFrame(scale).to_csv(RESULTS_DIR / "scale_postprocessed.csv", index=False)
    pd.DataFrame(utility).to_csv(RESULTS_DIR / "auc_by_group.csv", index=False)


if __name__ == "__main__":
    main()
