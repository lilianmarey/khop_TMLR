"""Held-out k-hop pairs for the per-target post-processing (Section 6.3).

The correction has one free parameter per adjusted pair and is otherwise
evaluated on the pairs it was optimized on.

For each (dataset, seed, target hop k), the training-graph pairs at distance
k are split 50/50 into a "fit" half and an "eval" half (seeded by the split
seed, independent of the train/test edge split). ``PostProcessor`` is built
on a k-hop matrix containing *only* the fit half, so ``apply()`` leaves every
eval-half pair's score untouched; NF^(k) is then computed twice on the
*eval* half alone (before and after), using the already-validated alpha
(Appendix C, Section "Selection of alpha") -- no new alpha search, since the
question here is generalization of a fixed correction, not re-tuning it.

Outputs ``results/<dataset>/seed_<seed>/post_heldout/<model>.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures"))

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

import _load  # figures/_load.py (noqa: E402)

from khopfair import metrics
from khopfair.config import BASE_MODELS, LR, MAIN_DATASETS, N_ITER, SEEDS
from khopfair.mitigation import GroupOffsetPostProcessor, PostProcessor


def split_half(A_tilde_k: sp.spmatrix, seed: int) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Two sparse matrices covering disjoint, randomly split halves of the
    upper-triangle pairs of ``A_tilde_k`` (then symmetrized)."""
    coo = sp.coo_matrix(A_tilde_k)
    keep = coo.row < coo.col
    r, c = coo.row[keep], coo.col[keep]
    rng = np.random.default_rng(seed)
    is_fit = rng.random(len(r)) < 0.5

    def build(mask):
        rr, cc = r[mask], c[mask]
        rows = np.r_[rr, cc]
        cols = np.r_[cc, rr]
        data = np.ones(len(rows))
        return sp.csr_matrix((data, (rows, cols)), shape=A_tilde_k.shape)

    return build(is_fit), build(~is_fit)


def run_one(dataset: str, seed: int, model: str, overwrite: bool) -> None:
    target = seed_dir(dataset, seed, "post_heldout") / f"{model}.csv"
    if target.exists() and not overwrite:
        print(f"[{dataset} seed={seed}] {model} cached")
        return

    meta = target_hops(dataset)
    targets = meta["target_k"]

    G = datasets.load(dataset)
    _, full_matrices = full_graph_structure(dataset, G)
    split = splits.make_split(dataset, G, seed)
    train_matrices = train_graph_structure(dataset, seed, split.G_train, max(meta["K"]))
    sensitive = datasets.sensitive_vector(G)
    groups = sorted(set(sensitive.tolist()))
    base_scores = load_scores(dataset, seed, model)

    chosen = _load.chosen_alpha("target", [dataset], [seed])
    chosen = chosen[chosen["model"] == model].set_index("target_k")["alpha"]

    rows = []
    for k in targets:
        if k not in chosen.index:
            print(f"[{dataset} seed={seed}] {model} k={k}: no validated alpha, skipping")
            continue
        alpha = float(chosen.loc[k])
        fit_mat, eval_mat = split_half(train_matrices[k], seed=seed * 1000 + k)

        nf_before = metrics.neighborhood_fairness(eval_mat, sensitive, base_scores, groups)
        nf_fit_before = metrics.neighborhood_fairness(fit_mat, sensitive, base_scores, groups)

        # full-capacity: one free parameter per pair (the paper's PostProcessor)
        processor = PostProcessor({k: fit_mat}, [k], base_scores, sensitive)
        processor.fit(n_iter=N_ITER, lr=LR, alpha=alpha)
        adjusted = processor.apply(base_scores)
        nf_after = metrics.neighborhood_fairness(eval_mat, sensitive, adjusted, groups)
        nf_fit_after = metrics.neighborhood_fairness(fit_mat, sensitive, adjusted, groups)
        full_results = evaluation.evaluate(adjusted, split, full_matrices, meta["K"], sensitive)

        # low-capacity: one offset per (group, group) pair at this k (generalizing baseline)
        offset_proc = GroupOffsetPostProcessor({k: fit_mat}, [k], base_scores, sensitive)
        offset_proc.fit(n_iter=N_ITER, lr=LR, alpha=alpha)
        offset_fit = offset_proc.apply_to_matrix(base_scores, {k: fit_mat})
        offset_eval = offset_proc.apply_to_matrix(base_scores, {k: eval_mat})
        nf_offset_fit_after = metrics.neighborhood_fairness(fit_mat, sensitive, offset_fit, groups)
        nf_offset_eval_after = metrics.neighborhood_fairness(eval_mat, sensitive, offset_eval, groups)
        offset_results = evaluation.evaluate(
            offset_proc.apply_to_matrix(base_scores, train_matrices), split, full_matrices,
            meta["K"], sensitive,
        )

        rows.append(
            {
                "dataset": dataset, "seed": seed, "model": model, "k": k, "alpha": alpha,
                "NF_eval_before": nf_before, "NF_eval_after": nf_after,
                "NF_fit_before": nf_fit_before, "NF_fit_after": nf_fit_after,
                "AUC": full_results["AUC"],
                "NF_offset_fit_after": nf_offset_fit_after,
                "NF_offset_eval_after": nf_offset_eval_after,
                "offset_AUC": offset_results["AUC"],
                "n_free_parameters_full": processor.n_pairs,
                "n_free_parameters_offset": offset_proc.n_free_parameters,
            }
        )
        print(
            f"[{dataset} seed={seed}] {model} k={k}: full-capacity eval-half NF "
            f"{nf_before:.4f} -> {nf_after:.4f} (fit {nf_fit_before:.4f} -> {nf_fit_after:.4f}); "
            f"offset ({offset_proc.n_free_parameters} params) eval-half NF "
            f"{nf_before:.4f} -> {nf_offset_eval_after:.4f} (fit {nf_fit_before:.4f} -> {nf_offset_fit_after:.4f})"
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
            for model in args.models:
                run_one(dataset, seed, model, args.overwrite)


if __name__ == "__main__":
    main()
