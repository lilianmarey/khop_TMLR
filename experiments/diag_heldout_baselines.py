"""Fairness-aware baselines on the held-out half of the k-hop pairs (Section 6.3).

``run_postprocess_heldout.py`` evaluates the corrections on the half of each
target hop's pairs they were not fitted on. This reads every baseline's gap on
that same half, so that the comparison holds on pairs no correction has seen.

Outputs ``results/heldout_baselines.csv``.
"""

from __future__ import annotations

import pandas as pd

from _common import RESULTS_DIR, datasets, load_scores, splits, target_hops, train_graph_structure
from run_postprocess_heldout import split_half

from khopfair import metrics
from khopfair.config import FAIRNESS_BASELINES, MAIN_DATASETS, SEEDS


def main() -> None:
    rows = []
    for dataset in MAIN_DATASETS:
        meta = target_hops(dataset)
        G = datasets.load(dataset)
        sensitive = datasets.sensitive_vector(G)
        groups = sorted(set(sensitive.tolist()))
        for seed in SEEDS:
            split = splits.make_split(dataset, G, seed)
            train = train_graph_structure(dataset, seed, split.G_train, max(meta["K"]))
            for k in meta["target_k"]:
                _, eval_half = split_half(train[k], seed=seed * 1000 + k)
                for name in (*FAIRNESS_BASELINES, "MORAL"):
                    scores = load_scores(dataset, seed, name)
                    rows.append(
                        {
                            "dataset": dataset, "seed": seed, "k": k, "model": name,
                            "NF_eval": metrics.neighborhood_fairness(eval_half, sensitive, scores, groups),
                        }
                    )
        print(dataset, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "heldout_baselines.csv", index=False)


if __name__ == "__main__":
    main()
