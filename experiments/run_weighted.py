"""Experiment 4 -- aggregated k-hop mitigation (Table 1).

Minimises the structural-bias-weighted aggregate of the per-hop gaps,

``NF~ = (sum_k NB^(k) NF^(k)) / |K_2|``,

over all the orders of ``K_2 = {k in K : k >= 2}`` at once (distance 1 holds the
existing edges, which the mitigation leaves alone, see
``config.MITIGATION_MIN_K``).  Because the supports of distinct orders are
disjoint (Property 3), this is a single optimisation over the concatenation of
the per-hop pair sets, with per-hop weights.

Outputs ``results/<dataset>/seed_<seed>/weighted/<model>.csv``.
"""

from __future__ import annotations

import argparse
import time

from _common import (
    datasets,
    evaluation,
    full_graph_structure,
    load_scores,
    loss_weights,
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
from khopfair.mitigation import PostProcessor


def run_one(dataset: str, seed: int, models: list[str], overwrite: bool) -> None:
    meta = target_hops(dataset)
    K = meta["K"]
    orders = mitigation_orders(K)
    # the *reported* NF~ is weighted by the full-graph NB^(k), like every
    # evaluated NF^(k); only the loss uses the training-graph NB^(k)
    nb = {int(k): v for k, v in meta["NB"].items()}

    G = datasets.load(dataset)
    _, full_matrices = full_graph_structure(dataset, G)
    split = splits.make_split(dataset, G, seed)
    train_matrices = train_graph_structure(dataset, seed, split.G_train, max(K))
    sensitive = datasets.sensitive_vector(G)

    # NF~ = sum_k NB^(k) NF^(k) / |K_2|: the per-hop weights of the loss,
    # with NB^(k) of the training graph (the test edges stay hidden).
    weights = loss_weights(train_matrices, orders, sensitive)

    for model_name in models:
        target = seed_dir(dataset, seed, "weighted") / f"{model_name}.csv"
        if target.exists() and not overwrite:
            print(f"[{dataset} seed={seed}] {model_name:6s} cached")
            continue

        base_scores = load_scores(dataset, seed, model_name)
        rows = []

        for alpha in ALPHA_GRID:
            started = time.perf_counter()
            processor = PostProcessor(
                train_matrices, orders, base_scores, sensitive, weights=weights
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
                f"[{dataset} seed={seed}] {model_name:6s} alpha={alpha:.0e} "
                f"AUC={results['AUC']:.3f} NF_mean={results['NF_mean']:.4f} "
                f"NF_weighted={results['NF_weighted']:.4f} "
                f"[{results['runtime_s']:.0f}s]"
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
