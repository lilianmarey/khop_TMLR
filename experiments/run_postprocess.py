"""Experiment 3b -- k-hop post-processing at a single target hop.

For each base model and each target hop, minimises
``l_post^(k) = NF^(k)(P') + alpha ||U ⊙ A~^(k)||_F`` over the whole alpha grid,
and evaluates the post-processed scores.

The k-hop structure used by the mitigation is that of the *training* graph
(no leakage); the metrics are computed on the full graph, as in Section 6.1, so
that the numbers are comparable with the baselines.  ``NF^(k)_train`` is also
reported, to expose how much of the mitigation transfers from the training
structure to the true one.

Outputs ``results/<dataset>/seed_<seed>/post/<model>.csv``.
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
from khopfair.config import ALPHA_GRID, BASE_MODELS, LR, MAIN_DATASETS, N_ITER, SEEDS
from khopfair.mitigation import PostProcessor


def run_one(dataset: str, seed: int, models: list[str], overwrite: bool) -> None:
    meta = target_hops(dataset)
    K, targets = meta["K"], meta["target_k"]

    G = datasets.load(dataset)
    _, full_matrices = full_graph_structure(dataset, G)
    split = splits.make_split(dataset, G, seed)
    train_matrices = train_graph_structure(dataset, seed, split.G_train, max(K))
    sensitive = datasets.sensitive_vector(G)
    groups = sorted(set(sensitive.tolist()))

    for model_name in models:
        target = seed_dir(dataset, seed, "post") / f"{model_name}.csv"
        if target.exists() and not overwrite:
            print(f"[{dataset} seed={seed}] {model_name:6s} cached")
            continue

        base_scores = load_scores(dataset, seed, model_name)
        rows = []

        for k in targets:
            for alpha in ALPHA_GRID:
                started = time.perf_counter()
                processor = PostProcessor(
                    train_matrices, [k], base_scores, sensitive
                ).fit(n_iter=N_ITER, lr=LR, alpha=alpha)
                adjusted = processor.apply(base_scores)

                results = evaluation.evaluate(
                    adjusted, split, full_matrices, K, sensitive
                )
                results.update(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "model": model_name,
                        "target_k": k,
                        "alpha": alpha,
                        "n_pairs": processor.n_pairs,
                        f"NF{k}_train": metrics.neighborhood_fairness(
                            train_matrices[k], sensitive, adjusted, groups
                        ),
                        "runtime_s": time.perf_counter() - started,
                    }
                )
                rows.append(results)
                print(
                    f"[{dataset} seed={seed}] {model_name:6s} k={k} "
                    f"alpha={alpha:.0e} AUC={results['AUC']:.3f} "
                    f"NF{k}={results[f'NF{k}']:.4f} "
                    f"[{results['runtime_s']:.0f}s]"
                )

        write_rows(target, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--models", nargs="*", default=BASE_MODELS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for dataset in args.datasets:
        for seed in args.seeds:
            run_one(dataset, seed, args.models, args.overwrite)


if __name__ == "__main__":
    main()
