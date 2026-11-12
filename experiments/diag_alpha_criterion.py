"""Robustness of the selection of alpha to the weight of its criterion (Appendix E).

The criterion weights relative utility twice as much as relative fairness.

The validation files (``results/<ds>/seed_*/validation/<model>.csv``) already
store, for every (method, target_k, alpha), the validation AUC and the
targeted fairness value needed to recompute the criterion
``w * perf_var - fair_var`` for any weight ``w`` -- no retraining needed.
This recomputes the chosen alpha under w in {1, 2 (paper default), 3}, looks
it up in the already-computed test-time results (``weighted/<model>.csv``
for the aggregated objective), and reports AUC / NF_weighted at the
resulting alpha for GCN -- the model Table 2 reports.

Output: ``results/alpha_criterion_robustness.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _load  # noqa: E402

from khopfair.config import MAIN_DATASETS, RESULTS_DIR, SEEDS  # noqa: E402

WEIGHTS = [1.0, 2.0, 3.0]
MODEL = "GCN"


def _validation_aggregated() -> pd.DataFrame:
    frame = _load.validation(MAIN_DATASETS, SEEDS)
    frame = frame[(frame["method"] == "aggregated") & (frame["model"] == MODEL)]
    frame["perf_var"] = (frame["val_AUC"] - frame["base_val_AUC"]) / frame["base_val_AUC"]
    frame["fair_var"] = (frame["value"] - frame["base_value"]) / frame["base_value"]
    return frame


def _pick_alpha(val: pd.DataFrame, weight: float) -> pd.DataFrame:
    val = val.copy()
    val["criterion_w"] = weight * val["perf_var"] - val["fair_var"]
    idx = val.groupby(["dataset", "seed"])["criterion_w"].idxmax()
    return val.loc[idx, ["dataset", "seed", "alpha"]].reset_index(drop=True)


def run() -> pd.DataFrame:
    val = _validation_aggregated()
    weighted = _load.weighted(MAIN_DATASETS, SEEDS)
    weighted = weighted[weighted["model"] == MODEL]
    weighted["_alpha_key"] = np.round(np.log10(weighted["alpha"]), 6)

    rows = []
    for w in WEIGHTS:
        chosen = _pick_alpha(val, w)
        chosen["_alpha_key"] = np.round(np.log10(chosen["alpha"]), 6)
        merged = weighted.merge(
            chosen.drop(columns="alpha"), on=["dataset", "seed", "_alpha_key"], how="inner"
        )
        for dataset in MAIN_DATASETS:
            d = merged[merged["dataset"] == dataset]
            if d.empty:
                continue
            rows.append(
                {
                    "weight": w,
                    "dataset": dataset,
                    "n_seeds": len(d),
                    "AUC": d["AUC"].mean(),
                    "NF_weighted": d["NF_weighted"].mean(),
                }
            )
    out = pd.DataFrame(rows).sort_values(["dataset", "weight"])
    out.to_csv(RESULTS_DIR / "alpha_criterion_robustness.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
    return out


if __name__ == "__main__":
    run()
