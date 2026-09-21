"""Baseline -- post-processing on statistical parity instead of k-hop fairness.

Same machinery as the aggregated k-hop post-processing (``run_weighted.py``):
the scores of the pairs at distance ``k in K_2`` of the training graph are
adjusted, with the same fidelity term and the same alpha grid, but the loss is
the dyadic gap ``|E[h | S = S'] - E[h | S != S']|`` over those pairs
(:class:`khopfair.mitigation.DyadicPostProcessor`). Comparing the two tells
whether lowering k-hop disparities is more than lowering statistical parity.

Outputs ``results/<dataset>/seed_<seed>/dyadic_post/<model>.csv``.
"""

from __future__ import annotations

import argparse
import time

from _common import (
    datasets,
    evaluation,
    full_graph_structure,
    load_scores,
    seed_dir,
    splits,
    target_hops,
    train_graph_structure,
    write_rows,
)

from khopfair import metrics
from khopfair.config import (
    ALPHA_GRID,
    LR,
    MAIN_DATASETS,
    N_ITER,
    SEEDS,
    WEIGHTED_MODELS,
    mitigation_orders,
)
from khopfair.mitigation import DyadicPostProcessor


def run_one(dataset: str, seed: int, models: list[str], overwrite: bool) -> None:
    meta = target_hops(dataset)
    K = meta["K"]
    orders = mitigation_orders(K)
    nb = {int(k): v for k, v in meta["NB"].items()}

    G = datasets.load(dataset)
    _, full_matrices = full_graph_structure(dataset, G)
    split = splits.make_split(dataset, G, seed)
    train_matrices = train_graph_structure(dataset, seed, split.G_train, max(K))
    sensitive = datasets.sensitive_vector(G)

    for model_name in models:
        target = seed_dir(dataset, seed, "dyadic_post") / f"{model_name}.csv"
        if target.exists() and not overwrite:
            print(f"[{dataset} seed={seed}] {model_name:6s} cached")
            continue

        base_scores = load_scores(dataset, seed, model_name)
        rows = []
        for alpha in ALPHA_GRID:
            started = time.perf_counter()
            processor = DyadicPostProcessor(
                train_matrices, orders, base_scores, sensitive
            ).fit(n_iter=N_ITER, lr=LR, alpha=alpha)
            adjusted = processor.apply(base_scores)

            results = evaluation.evaluate(adjusted, split, full_matrices, K, sensitive)
            nf_by_k = {k: results[f"NF{k}"] for k in orders}
            results.update(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "model": model_name,
                    "alpha": alpha,
                    "NF_mean": metrics.mean_nf(nf_by_k),
                    "NF_weighted": metrics.weighted_nf(nf_by_k, nb),
                    "runtime_s": time.perf_counter() - started,
                }
            )
            rows.append(results)
            print(
                f"[{dataset} seed={seed}] {model_name:6s} SP-post alpha={alpha:.0e} "
                f"AUC={results['AUC']:.3f} SP={results['SP']:.4f} "
                f"NF_weighted={results['NF_weighted']:.4f} [{results['runtime_s']:.0f}s]"
            )
        write_rows(target, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--models", nargs="*", default=WEIGHTED_MODELS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for dataset in args.datasets:
        for seed in args.seeds:
            run_one(dataset, seed, args.models, args.overwrite)


if __name__ == "__main__":
    main()
