"""Cross-order coupling: targeted against random edges, levels against steps.

For every target order reached by at least 10 added edges and every other
order, compares the relative change of NB^(k) under the greedy run with its
mean over the random repeats after the same number of edges (Section 6.2). Also
correlates the trajectories on their levels, which trend, and on their
step-wise changes, which do not.

Outputs ``results/crosshop_pairs.csv`` and ``results/crosshop_summary.csv``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from _common import RESULTS_DIR, dataset_dir

from khopfair.config import MAIN_DATASETS

MIN_EDGES = 10
ALPHA = 0.01


def relative_change(frame: pd.DataFrame, iteration: int) -> float:
    frame = frame.sort_values("iteration")
    start = frame["NB"].iloc[0]
    end = frame[frame["iteration"] == min(iteration, frame["iteration"].max())]["NB"].iloc[0]
    return (end - start) / start


def correlation(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan
    return pearsonr(x, y)


def compare(dataset: str) -> pd.DataFrame:
    targeted = pd.read_csv(dataset_dir(dataset) / "rewiring.csv")
    random_runs = pd.read_csv(dataset_dir(dataset) / "rewiring_random_null.csv")
    rows = []
    for target, run in targeted.groupby("target_k"):
        n_edges = run["iteration"].max()
        if n_edges < MIN_EDGES:
            continue
        reference = run[run["k"] == target].sort_values("iteration")["NB"].to_numpy()
        for k in sorted(set(run["k"]) - {target}):
            trajectory = run[run["k"] == k].sort_values("iteration")["NB"].to_numpy()
            if trajectory[0] <= 0:
                continue
            draws = [
                relative_change(repeat, n_edges)
                for _, repeat in random_runs[random_runs["k"] == k].groupby("repeat")
            ]
            r_level, p_level = correlation(reference, trajectory)
            r_step, p_step = correlation(np.diff(reference), np.diff(trajectory))
            rows.append(
                {
                    "dataset": dataset, "target": target, "k": k, "n_edges": n_edges,
                    "targeted": (trajectory[-1] - trajectory[0]) / trajectory[0],
                    "random": np.mean(draws), "random_sd": np.std(draws, ddof=1),
                    "r_level": r_level, "p_level": p_level, "r_step": r_step, "p_step": p_step,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    warnings.simplefilter("ignore")
    table = pd.concat([compare(dataset) for dataset in MAIN_DATASETS], ignore_index=True)
    table["same_sign"] = np.sign(table["targeted"]) == np.sign(table["random"])
    table["targeted_larger"] = table["targeted"].abs() > table["random"].abs()
    table["clear_random"] = table["random"].abs() > table["random_sd"]
    table["ratio"] = (table["random"] / table["targeted"]).abs()
    table["significant_level"] = table["p_level"] < ALPHA
    table["significant_step"] = (table["p_step"] < ALPHA) & (np.sign(table["r_step"]) == np.sign(table["r_level"]))
    table["sign_matches_change"] = np.sign(table["r_level"]) == -np.sign(table["targeted"])
    table.to_csv(RESULTS_DIR / "crosshop_pairs.csv", index=False)

    summary = table.groupby("dataset", sort=False).agg(
        pairs=("same_sign", "size"),
        same_sign=("same_sign", "sum"),
        targeted_larger=("targeted_larger", "sum"),
        median_ratio=("ratio", "median"),
        median_abs_r_level=("r_level", lambda s: s.abs().median()),
        median_abs_r_step=("r_step", lambda s: s.abs().median()),
        significant_level=("significant_level", "sum"),
        significant_step=("significant_step", "sum"),
        sign_matches_change=("sign_matches_change", "sum"),
    )
    summary.to_csv(RESULTS_DIR / "crosshop_summary.csv")
    print(summary.round(2).to_string())
    clear = table[table["clear_random"]]
    print(f"random above its sd: {len(clear)}, same sign: {clear['same_sign'].sum()}")
    print(table[table["significant_level"] & ~table["sign_matches_change"]][["dataset", "target", "k", "r_level", "targeted"]])


if __name__ == "__main__":
    main()
