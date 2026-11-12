"""Trade-off curves between AUC and the fairness gaps (Figure 18).

The aggregated post-processing and the post-processing on SP are evaluated on a
denser alpha grid than ``ALPHA_GRID``, and each fairness-aware baseline that has
a fairness-strength parameter over a grid of that parameter. FairWalk, DeBayes,
EDITS and MORAL have none and stay points. The value used everywhere else in the
paper is not rerun: the figure reads it from the stored results.

Rows are appended one at a time, seed by seed, so an interrupted run resumes
where it stopped and the first seeds give a usable preview.

Outputs ``results/frontiers/<dataset>/<method>.csv``: the columns depend on the
orders of each graph.
"""

from __future__ import annotations

import argparse
import time

import pandas as pd
from _common import (
    RESULTS_DIR,
    datasets,
    evaluation,
    full_graph_structure,
    load_scores,
    loss_weights,
    splits,
    support_for,
    target_hops,
    train_graph_structure,
)

from khopfair import registry
from khopfair.config import LR, MAIN_DATASETS, N_ITER, SEEDS, WEIGHTED_TARGET_MODEL, mitigation_orders
from khopfair.mitigation import DyadicPostProcessor, PostProcessor

#: denser around the values where the corrections start to move the scores
FRONTIER_ALPHAS = [
    1e-6, 1e-5, 3e-5, 1e-4, 1.5e-4, 2e-4, 3e-4, 4e-4, 5e-4, 7e-4,
    1e-3, 1.5e-3, 2e-3, 3e-3, 5e-3, 7e-3, 1e-2, 2e-2, 5e-2, 1e-1,
]
#: baseline -> (attribute of its class, values other than the default)
SWEEPS = {
    "UGE": ("reg_weight", [0.1, 1.0, 3.0, 30.0, 100.0, 300.0, 1000.0, 10000.0]),
    "CrossWalk": ("alpha", [0.1, 0.3, 0.7, 0.9]),
    "FairMILE": ("lambda_fl", [0.0, 0.1, 0.3, 0.7, 0.9]),
    "Graphair": ("adversary_weight", [0.01, 0.03, 0.3, 1.0, 3.0, 10.0]),
}
POST_PROCESSING = ("NF", "SP")


def output_path(dataset: str, method: str):
    folder = RESULTS_DIR / "frontiers" / dataset
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{method}.csv"


def done_keys(dataset: str, method: str) -> set[tuple]:
    path = output_path(dataset, method)
    if not path.exists():
        return set()
    frame = pd.read_csv(path)
    return set(zip(frame["seed"], frame["value"]))


def append_row(dataset: str, method: str, row: dict) -> None:
    path = output_path(dataset, method)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def run_post_processing(dataset: str, seed: int, kind: str) -> None:
    method = f"{WEIGHTED_TARGET_MODEL}-{kind}"
    done = done_keys(dataset, method)
    if all((seed, alpha) in done for alpha in FRONTIER_ALPHAS):
        return
    meta = target_hops(dataset)
    K = meta["K"]
    orders = mitigation_orders(K)
    G = datasets.load(dataset)
    _, full = full_graph_structure(dataset, G)
    split = splits.make_split(dataset, G, seed)
    train = train_graph_structure(dataset, seed, split.G_train, max(K))
    sensitive = datasets.sensitive_vector(G)
    base = load_scores(dataset, seed, WEIGHTED_TARGET_MODEL)
    for alpha in FRONTIER_ALPHAS:
        if (seed, alpha) in done:
            continue
        started = time.perf_counter()
        if kind == "NF":
            processor = PostProcessor(train, orders, base, sensitive, weights=loss_weights(train, orders, sensitive))
        else:
            processor = DyadicPostProcessor(train, orders, base, sensitive)
        processor.fit(n_iter=N_ITER, lr=LR, alpha=alpha)
        results = evaluation.evaluate(processor.apply(base), split, full, K, sensitive)
        results.update(dataset=dataset, seed=seed, method=method, value=alpha, runtime_s=time.perf_counter() - started)
        append_row(dataset, method, results)
        print(f"[{dataset} seed={seed}] {method} alpha={alpha:g} AUC={results['AUC']:.3f} [{results['runtime_s']:.0f}s]", flush=True)


def run_baseline(dataset: str, seed: int, name: str) -> None:
    attribute, values = SWEEPS[name]
    done = done_keys(dataset, name)
    if all((seed, value) in done for value in values):
        return
    meta = target_hops(dataset)
    K = meta["K"]
    G = datasets.load(dataset)
    _, full = full_graph_structure(dataset, G)
    split = splits.make_split(dataset, G, seed)
    train = train_graph_structure(dataset, seed, split.G_train, max(K))
    sensitive = datasets.sensitive_vector(G)
    support = support_for(full, train, K, split)
    for value in values:
        if (seed, value) in done:
            continue
        started = time.perf_counter()
        model = registry.build(name, split)
        setattr(model, attribute, value)
        scores = model.fit().score_support(support)
        results = evaluation.evaluate(scores, split, full, K, sensitive)
        results.update(dataset=dataset, seed=seed, method=name, value=value, runtime_s=time.perf_counter() - started)
        append_row(dataset, name, results)
        print(f"[{dataset} seed={seed}] {name} {attribute}={value:g} AUC={results['AUC']:.3f} [{results['runtime_s']:.0f}s]", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="*", default=[*POST_PROCESSING, *SWEEPS])
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    args = parser.parse_args()
    for seed in args.seeds:
        for dataset in args.datasets:
            for method in args.methods:
                if method in POST_PROCESSING:
                    run_post_processing(dataset, seed, method)
                else:
                    run_baseline(dataset, seed, method)


if __name__ == "__main__":
    main()
