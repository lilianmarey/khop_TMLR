"""Scalability study (Figure 6).

Two runtimes, across every dataset including the large Deezer graph:

* computing the structural bias ``NB^(k)`` -- dominated by building
  ``A~^(k)``, hence growing with ``k``;
* 100 minimisation steps of ``l_post^(k)`` -- dominated by the number of pairs
  at exact distance ``k``.  By default at the target hops; ``--post-ks`` sets
  the orders instead (the paper uses ``1 2 3 4 5 6`` on every dataset).  The
  pairs are found by breadth-first search rather than read from the k-hop
  matrices, which Deezer cannot hold beyond ``k = 3``.

Outputs ``results/timings/bias.csv`` and ``results/timings/postprocessing.csv``.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from _common import (
    datasets,
    evaluation,
    khop,
    splits,
    target_hops,
    write_rows,
)

from khopfair import registry
from khopfair.config import LR, RESULTS_DIR, SCALABILITY_DATASETS
from khopfair.mitigation import PostProcessor

TIMING_MODEL = "GCN"


def time_bias(dataset_names: list[str], repeats: int) -> None:
    rows = []
    for dataset in dataset_names:
        G = datasets.load(dataset)
        K = target_hops(dataset)["K"]
        sensitive = datasets.sensitive_vector(G)

        for k in K:
            for repeat in range(repeats):
                started = time.perf_counter()
                matrices = khop.khop_matrices(G, k)
                evaluation.structural_bias_profile(matrices, [k], sensitive)
                rows.append(
                    {
                        "dataset": dataset,
                        "k": k,
                        "repeat": repeat,
                        "time_s": time.perf_counter() - started,
                    }
                )
            print(f"{dataset:10s} NB k={k}: {rows[-1]['time_s']:.3f}s")
        # written after every dataset, so a killed job keeps what it measured
        write_rows(RESULTS_DIR / "timings" / "bias.csv", rows)


def time_postprocessing(
    dataset_names: list[str], repeats: int, n_iter: int, post_ks: list[int] | None
) -> None:
    rows = []
    for dataset in dataset_names:
        ks = post_ks or target_hops(dataset)["target_k"]

        G = datasets.load(dataset)
        split = splits.make_split(dataset, G, seed=0)
        sensitive = datasets.sensitive_vector(G)
        n = G.number_of_nodes()

        started = time.perf_counter()
        pairs_by_k = khop.pairs_by_distance(G, ks)
        print(f"{dataset:10s} pairs at k={ks}: {time.perf_counter() - started:.0f}s")

        model = registry.build(TIMING_MODEL, split).fit()
        for k in ks:
            r, c = pairs_by_k[k]
            if len(r) == 0:
                print(f"{dataset:10s} post k={k}: no pair at this distance")
                continue
            values = model.score_pairs(np.stack([r, c], axis=1))

            for repeat in range(repeats):
                processor = PostProcessor.from_pairs(
                    {k: (r, c)}, {k: values}, sensitive, n
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                started = time.perf_counter()
                processor.fit(n_iter=n_iter, lr=LR, alpha=0.0)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                rows.append(
                    {
                        "dataset": dataset,
                        "k": k,
                        "repeat": repeat,
                        "n_pairs": processor.n_pairs,
                        "n_iter": n_iter,
                        "time_s": time.perf_counter() - started,
                    }
                )
                del processor
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(
                f"{dataset:10s} post k={k}: {rows[-1]['time_s']:.3f}s "
                f"({rows[-1]['n_pairs']:,} pairs)"
            )
            # written after every order, so a killed job keeps what it measured
            write_rows(RESULTS_DIR / "timings" / "postprocessing.csv", rows)
            del values
        del pairs_by_k


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=SCALABILITY_DATASETS)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--n-iter", type=int, default=100)
    parser.add_argument("--skip-bias", action="store_true")
    parser.add_argument("--skip-post", action="store_true")
    parser.add_argument("--post-ks", nargs="*", type=int, default=None,
                        help="orders timed for post-processing (default: target hops)")
    args = parser.parse_args()

    if not args.skip_bias:
        time_bias(args.datasets, args.repeats)
    if not args.skip_post:
        time_postprocessing(args.datasets, args.repeats, args.n_iter, args.post_ks)


if __name__ == "__main__":
    main()
