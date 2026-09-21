"""Assemble the experiment outputs into tidy dataframes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from khopfair.config import (  # noqa: E402
    ALL_MODELS,
    ALPHA_CRITERION_PERF_WEIGHT,
    MAIN_DATASETS,
    RESULTS_DIR,
    SEEDS,
)


def structure(dataset: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / dataset / "structure.csv")


def meta(dataset: str) -> dict:
    with open(RESULTS_DIR / dataset / "target_k.json") as fh:
        return json.load(fh)


def _stack(pattern_dir: str, datasets, seeds) -> pd.DataFrame:
    frames = []
    for dataset in datasets:
        for seed in seeds:
            directory = RESULTS_DIR / dataset / f"seed_{seed}" / pattern_dir
            if not directory.exists():
                continue
            for path in sorted(directory.glob("*.csv")):
                frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(f"no results under */{pattern_dir}/")
    frame = pd.concat(frames, ignore_index=True)
    # Results written before the DP -> SP rename carry the old column name.
    if "DP" in frame and "SP" not in frame:
        frame = frame.rename(columns={"DP": "SP"})
    # A disabled baseline may still have results on disk for the datasets it
    # ran on; loading them would put a partial series in the figures.
    if "model" in frame:
        frame = frame[frame["model"].isin(ALL_MODELS)]
    return frame.reset_index(drop=True)


def baselines(datasets=MAIN_DATASETS, seeds=SEEDS) -> pd.DataFrame:
    """One row per (dataset, seed, model): AUC, SP, EO, NF1..NFk."""
    return _stack("eval", datasets, seeds)


def postprocessed(datasets=MAIN_DATASETS, seeds=SEEDS) -> pd.DataFrame:
    """One row per (dataset, seed, model, target_k, alpha)."""
    return _stack("post", datasets, seeds)


def weighted(datasets=MAIN_DATASETS, seeds=SEEDS) -> pd.DataFrame:
    """One row per (dataset, seed, model, alpha) for the aggregated objective."""
    return _stack("weighted", datasets, seeds)


def dyadic_post(datasets=MAIN_DATASETS, seeds=SEEDS) -> pd.DataFrame:
    """One row per (dataset, seed, model, alpha) for the SP post-processing."""
    return _stack("dyadic_post", datasets, seeds)


def validation(datasets=MAIN_DATASETS, seeds=SEEDS) -> pd.DataFrame:
    """Alpha selection on the validation split (``run_validation.py``)."""
    return _stack("validation", datasets, seeds)


def chosen_alpha(method: str, datasets=MAIN_DATASETS, seeds=SEEDS) -> pd.DataFrame:
    """The alpha picked on validation, per (dataset, seed, model, target_k).

    ``method`` is ``target`` (per-hop), ``aggregated`` (NF~) or ``dyadic`` (SP).
    """
    frame = validation(datasets, seeds)
    frame = frame[frame["method"] == method]
    best = frame.loc[
        frame.groupby(["dataset", "seed", "model", "target_k"])["criterion"].idxmax()
    ]
    return best[["dataset", "seed", "model", "target_k", "alpha"]].reset_index(drop=True)


def select_validated(
    results: pd.DataFrame,
    base: pd.DataFrame,
    method: str,
    fairness_column: str | None = None,
) -> pd.DataFrame:
    """Rows of ``results`` at the alpha chosen on validation.

    ``results`` holds the post-processed model evaluated on the test pairs for
    every alpha of the grid (``post``, ``weighted`` or ``dyadic_post``). The
    returned rows also carry the un-processed model's AUC and targeted
    quantity (``base_AUC``, ``base_<column>``), as :func:`select_alpha` does.
    """
    frame = results.copy()
    if "target_k" not in frame:
        frame["target_k"] = 0
    chosen = chosen_alpha(method, sorted(frame["dataset"].unique()))
    # alpha values are written and read back as floats: match on their log
    frame["_alpha_key"] = np.round(np.log10(frame["alpha"]), 6)
    chosen["_alpha_key"] = np.round(np.log10(chosen["alpha"]), 6)
    keys = ["dataset", "seed", "model", "target_k", "_alpha_key"]
    selected = frame.merge(chosen.drop(columns="alpha"), on=keys, how="inner")

    reference = base.set_index(["dataset", "seed", "model"])
    rows = []
    for _, row in selected.iterrows():
        try:
            ref = reference.loc[(row["dataset"], row["seed"], row["model"])]
        except KeyError:
            continue
        column = fairness_column or f"NF{int(row['target_k'])}"
        row = row.copy()
        row["base_AUC"] = float(ref["AUC"])
        if column in ref:
            row[f"base_{column}"] = float(ref[column])
        rows.append(row)
    return pd.DataFrame(rows).drop(columns="_alpha_key").reset_index(drop=True)


def select_alpha(
    post: pd.DataFrame,
    base: pd.DataFrame,
    metric_column: str = "target_k",
    fairness_column: str | None = None,
) -> pd.DataFrame:
    """Pick one alpha per (dataset, seed, model, target).

    The grid search maximises ``2 * relative AUC variation - relative NF
    variation`` against the un-processed model, i.e. a weighted trade-off
    between predictive performance and the targeted k-hop gap (Section 6.2).
    """
    reference = base.set_index(["dataset", "seed", "model"])
    rows = []

    group_keys = ["dataset", "seed", "model"]
    if metric_column:
        group_keys = group_keys + [metric_column]

    for keys, group in post.groupby(group_keys):
        dataset, seed, model = keys[:3]
        target = keys[3] if metric_column else None
        try:
            ref = reference.loc[(dataset, seed, model)]
        except KeyError:
            continue

        nf_column = fairness_column or f"NF{int(target)}"
        base_auc = float(ref["AUC"])
        base_nf = float(ref[nf_column])
        if base_auc == 0 or base_nf == 0:
            continue

        scored = group.assign(
            perf_var=(group["AUC"] - base_auc) / base_auc,
            nf_var=(group[nf_column] - base_nf) / base_nf,
        )
        scored["criterion"] = (
            ALPHA_CRITERION_PERF_WEIGHT * scored["perf_var"] - scored["nf_var"]
        )
        best = scored.sort_values("criterion").iloc[-1].copy()
        best["base_AUC"] = base_auc
        best[f"base_{nf_column}"] = base_nf
        rows.append(best)

    return pd.DataFrame(rows).reset_index(drop=True)
