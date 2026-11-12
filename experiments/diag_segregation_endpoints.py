"""Who the recommendations of Section 6.5 touch, per strategy.

Directly measures the behaviour Section 3.1 attributes to dyadic fairness: do
the recommended inter-group pairs join nodes whose neighbourhoods are already
diverse? Also records the degree of the endpoints, which the k-hop greedy could
be driven by. Everything is read on the training graph, before recommendation.

Outputs ``results/segregation_endpoints.csv``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from _common import RESULTS_DIR, datasets, seed_dir, splits

from khopfair.config import SEEDS

DATASETS = ["polblogs", "facebook", "pokec", "citeseer"]
MODELS = ["GCN", "SAGE"]


def main() -> None:
    rows = []
    for dataset in DATASETS:
        G = datasets.load(dataset)
        sensitive = datasets.sensitive_vector(G)
        for seed in SEEDS:
            train = splits.make_split(dataset, G, seed).G_train
            degree = dict(train.degree())
            neighbour_groups = {v: {int(sensitive[u]) for u in train[v]} for v in train}
            segregated = {v: len(g) == 1 for v, g in neighbour_groups.items()}
            diverse = {v: len(g) > 1 for v, g in neighbour_groups.items()}
            for model in MODELS:
                frame = pd.read_csv(seed_dir(dataset, seed, "segregation") / f"{model}.csv")
                for strategy, group in frame[frame["step"] > 0].groupby("strategy"):
                    u, v = group["u"].to_numpy(int), group["v"].to_numpy(int)
                    ends = np.r_[u, v]
                    last = frame[frame["strategy"] == strategy].sort_values("step")
                    rows.append(
                        {
                            "dataset": dataset, "seed": seed, "model": model, "strategy": strategy,
                            "freed": last["segregated"].iloc[0] - last["segregated"].iloc[-1],
                            "hits": last["test_hits"].iloc[-1],
                            "inter": float(np.mean(sensitive[u] != sensitive[v])),
                            "both_diverse": float(np.mean([diverse.get(a, False) and diverse.get(b, False) for a, b in zip(u, v)])),
                            "endpoints_segregated": float(np.mean([segregated.get(x, False) for x in ends])),
                            "median_degree": float(np.median([degree.get(x, 0) for x in ends])),
                        }
                    )
        print(dataset, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "segregation_endpoints.csv", index=False)


if __name__ == "__main__":
    main()
