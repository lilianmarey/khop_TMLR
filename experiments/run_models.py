"""Experiment 1b / 3a -- train and evaluate every link predictor.

For one (dataset, seed): trains the three standard predictors and the seven
fairness-aware baselines under the shared protocol, evaluates AUC, SP, EO and
``NF^(k)`` for every ``k`` in ``K``, and stores the scores on the evaluation
support so that post-processing can reuse them without retraining.

Outputs ``results/<dataset>/seed_<seed>/eval/<model>.csv`` and
``results/<dataset>/seed_<seed>/scores/<model>.npz``.
"""

from __future__ import annotations

import argparse
import time
import traceback

from _common import (
    datasets,
    evaluation,
    full_graph_structure,
    load_scores,
    save_scores,
    score_path,
    seed_dir,
    splits,
    support_for,
    train_graph_structure,
    write_rows,
)

from khopfair import registry
from khopfair.config import ALL_MODELS, MAIN_DATASETS, SEEDS


def run_one(dataset: str, seed: int, models: list[str], overwrite: bool) -> None:
    G = datasets.load(dataset)
    K, full_matrices = full_graph_structure(dataset, G)
    split = splits.make_split(dataset, G, seed)
    train_matrices = train_graph_structure(dataset, seed, split.G_train, max(K))
    sensitive = datasets.sensitive_vector(G)

    support = support_for(full_matrices, train_matrices, K, split)
    print(
        f"[{dataset} seed={seed}] n={G.number_of_nodes()} K={K} "
        f"support={len(support):,} pairs"
    )

    for model_name in models:
        target = seed_dir(dataset, seed, "eval") / f"{model_name}.csv"
        if target.exists() and score_path(dataset, seed, model_name).exists() and not overwrite:
            print(f"  {model_name:10s} cached")
            continue

        started = time.perf_counter()
        try:
            model = registry.build(model_name, split).fit()
            scores = model.score_support(support)
            save_scores(dataset, seed, model_name, scores)

            results = evaluation.evaluate(scores, split, full_matrices, K, sensitive)
            results.update(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "model": model_name,
                    "runtime_s": time.perf_counter() - started,
                }
            )
            write_rows(target, [results])
            print(
                f"  {model_name:10s} AUC={results['AUC']:.3f} "
                f"SP={results['SP']:.3f} EO={results['EO']:.3f} "
                + " ".join(f"NF{k}={results[f'NF{k}']:.3f}" for k in K)
                + f"  [{results['runtime_s']:.0f}s]"
            )
        except Exception:
            print(f"  {model_name:10s} FAILED")
            traceback.print_exc()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--models", nargs="*", default=ALL_MODELS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for dataset in args.datasets:
        for seed in args.seeds:
            run_one(dataset, seed, args.models, args.overwrite)


if __name__ == "__main__":
    main()
