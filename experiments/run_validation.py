"""Selection of alpha on a validation split.

The test pairs are never used to choose alpha. For each dataset, seed and base
model:

1. 10% of the training edges, and as many training negatives, are held out as
   validation pairs (``splits.make_validation_split``);
2. an auxiliary copy of the model is trained on the remaining training data;
3. its scores are post-processed with the k-hop structure of the reduced
   training graph, for every alpha of the grid and for the three mitigations
   of the paper: per target hop (``NF^(k)``), aggregated (``NF~`` over
   ``K_2``) and dyadic (``SP``, the baseline);
4. each alpha gets the criterion ``2 * dAUC / AUC - dF / F``, where the AUC is
   measured on the validation pairs and ``F`` is the targeted quantity:
   ``NF^(k)`` or ``NF~`` on the reduced training graph, ``SP`` on the
   validation pairs.

The alpha with the highest criterion is then applied to the model trained on
the full training data (``figures/_load.select_validated``).

Outputs ``results/<dataset>/seed_<seed>/validation/<model>.csv``.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from _common import (
    datasets,
    khop,
    loss_weights,
    registry_build,
    seed_dir,
    splits,
    target_hops,
    write_rows,
)

from khopfair import metrics
from khopfair.config import (
    ALPHA_CRITERION_PERF_WEIGHT,
    ALPHA_GRID,
    BASE_MODELS,
    LR,
    MAIN_DATASETS,
    N_ITER,
    SEEDS,
    VALIDATION_SIZE,
    mitigation_orders,
)
from khopfair.evaluation import upper_triangle_pairs
from khopfair.mitigation import DyadicPostProcessor, PostProcessor


def _criterion(auc: float, base_auc: float, value: float, base_value: float) -> float:
    perf = (auc - base_auc) / base_auc
    fair = (value - base_value) / base_value if base_value > 0 else 0.0
    return ALPHA_CRITERION_PERF_WEIGHT * perf - fair


METHODS = ("target", "aggregated", "dyadic")


def run_one(dataset: str, seed: int, models: list[str], overwrite: bool,
            methods: tuple[str, ...] = METHODS) -> None:
    meta = target_hops(dataset)
    K = meta["K"]
    orders = mitigation_orders(K)
    targets = meta["target_k"]

    G = datasets.load(dataset)
    sensitive = datasets.sensitive_vector(G)
    groups = sorted(set(sensitive.tolist()))
    split = splits.make_split(dataset, G, seed)
    inner = splits.make_validation_split(split, VALIDATION_SIZE)
    matrices = khop.khop_matrices(
        inner.G_train, max(K), cache_path=seed_dir(dataset, seed) / "khop_validation.pkl"
    )
    val_pos, val_neg = inner.test_edges, inner.test_neg
    # NF~ on the reduced graph, weighted by its own NB^(k), as the final
    # post-processing is weighted by the NB^(k) of the training graph
    weights = loss_weights(matrices, orders, sensitive)
    nb = {k: w * len(orders) for k, w in weights.items()}
    support = np.unique(
        np.vstack(
            [upper_triangle_pairs(matrices[k]) for k in orders]
            + [np.asarray([sorted(p) for p in list(val_pos) + list(val_neg)])]
        ),
        axis=0,
    )

    def nf(k, scores):
        return metrics.neighborhood_fairness(matrices[k], sensitive, scores, groups)

    for model_name in models:
        target = seed_dir(dataset, seed, "validation") / f"{model_name}.csv"
        partial = tuple(methods) != METHODS
        if target.exists() and not overwrite and not partial:
            print(f"[{dataset} seed={seed}] {model_name:6s} cached")
            continue

        started = time.perf_counter()
        scores = registry_build(model_name, inner).fit().score_support(support)
        base_auc = metrics.auc(val_pos, val_neg, scores)
        base_sp = metrics.statistical_parity(val_pos, val_neg, scores, sensitive)
        base_nf = {k: nf(k, scores) for k in orders}
        base_nfw = metrics.weighted_nf(base_nf, nb)

        rows = []

        def record(method, k, alpha, adjusted, value, base_value):
            auc = metrics.auc(val_pos, val_neg, adjusted)
            rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "model": model_name,
                    "method": method,
                    "target_k": k,
                    "alpha": alpha,
                    "val_AUC": auc,
                    "base_val_AUC": base_auc,
                    "value": value,
                    "base_value": base_value,
                    "criterion": _criterion(auc, base_auc, value, base_value),
                }
            )

        for k in (targets if "target" in methods else []):
            for alpha in ALPHA_GRID:
                processor = PostProcessor(matrices, [k], scores, sensitive)
                adjusted = processor.fit(n_iter=N_ITER, lr=LR, alpha=alpha).apply(scores)
                record("target", k, alpha, adjusted, nf(k, adjusted), base_nf[k])

        for alpha in (ALPHA_GRID if "aggregated" in methods else []):
            processor = PostProcessor(matrices, orders, scores, sensitive, weights=weights)
            adjusted = processor.fit(n_iter=N_ITER, lr=LR, alpha=alpha).apply(scores)
            value = metrics.weighted_nf({k: nf(k, adjusted) for k in orders}, nb)
            record("aggregated", 0, alpha, adjusted, value, base_nfw)

        for alpha in (ALPHA_GRID if "dyadic" in methods else []):
            processor = DyadicPostProcessor(matrices, orders, scores, sensitive)
            adjusted = processor.fit(n_iter=N_ITER, lr=LR, alpha=alpha).apply(scores)
            value = metrics.statistical_parity(val_pos, val_neg, adjusted, sensitive)
            record("dyadic", 0, alpha, adjusted, value, base_sp)

        if partial and target.exists():
            # keep the other methods' rows, replace the recomputed ones
            kept = pd.read_csv(target)
            kept = kept[~kept["method"].isin(methods)]
            rows = kept.to_dict("records") + rows
        write_rows(target, rows)
        chosen = {}
        for row in rows:
            key = (row["method"], row["target_k"])
            if key not in chosen or row["criterion"] > chosen[key]["criterion"]:
                chosen[key] = row
        summary = ", ".join(
            f"{m}{'' if k == 0 else k}:{r['alpha']:.0e}" for (m, k), r in chosen.items()
        )
        print(
            f"[{dataset} seed={seed}] {model_name:6s} val AUC={base_auc:.3f} "
            f"chosen alpha {summary} [{time.perf_counter() - started:.0f}s]"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--models", nargs="*", default=BASE_MODELS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--methods", nargs="*", default=list(METHODS), choices=METHODS,
                        help="recompute only these methods, keeping the other rows")
    args = parser.parse_args()

    for dataset in args.datasets:
        for seed in args.seeds:
            run_one(dataset, seed, args.models, args.overwrite, tuple(args.methods))


if __name__ == "__main__":
    main()
