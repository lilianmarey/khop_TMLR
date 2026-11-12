"""Figure 18 -- Pareto frontiers between AUC and the fairness gaps.

One row per graph, one column per gap (NF~, SP, EO). Each method with a
fairness-strength parameter is drawn as the frontier of its non-dominated means
over the seeds: the aggregated post-processing of GCN over the alpha grid,
starting from GCN itself, with a dot per value of alpha on its frontier, and
UGE, CrossWalk, FairMILE and Graphair over their own parameter, including the
value used in the rest of the paper. FairWalk, DeBayes, EDITS and MORAL have no
such parameter and stay points. Up and to the left is better.

Reads ``results/frontiers/`` (``run_frontiers.py``) and the stored results.
"""

from __future__ import annotations

import argparse

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

import _load
import _style
from _style import DATASET_LABELS, FAMILY_COLORS, MARKERS
from tables import _moral_frame, _with_aggregates

from khopfair.config import MAIN_DATASETS, RESULTS_DIR, WEIGHTED_TARGET_MODEL

GAPS = [("NF_weighted", r"$\widetilde{NF}$"), ("SP", "SP"), ("EO", "EO")]
SWEPT = {"UGE": _style.GREEN, "CrossWalk": _style.PURPLE, "FairMILE": "#444444", "Graphair": _style.SKY}
POINTS = ["FairWalk", "DeBayes", "EDITS", "MORAL"]
OURS_COLOR = FAMILY_COLORS["ours"]
FAIR_COLOR = FAMILY_COLORS["fair"]
TICKS = [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0]


def frontier(gap: np.ndarray, auc: np.ndarray) -> np.ndarray:
    """Indices of the non-dominated points, by increasing gap and AUC."""
    order = np.lexsort((-auc, gap))
    best, keep = -np.inf, []
    for i in order:
        if auc[i] > best:
            keep.append(i)
            best = auc[i]
    return np.asarray(keep)


def swept(dataset: str, method: str, start: pd.DataFrame) -> pd.DataFrame:
    """Means per parameter value, over the seeds done, with the method's own point."""
    path = RESULTS_DIR / "frontiers" / dataset / f"{method}.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = _with_aggregates(pd.read_csv(path), [dataset])
    per_seed = frame.groupby("seed")["value"].nunique()
    seeds = per_seed[per_seed == per_seed.max()].index
    frame = frame[frame["seed"].isin(seeds)]
    columns = [g for g, _ in GAPS] + ["AUC"]
    means = frame.groupby("value")[columns].mean().reset_index()
    own = start[start["seed"].isin(seeds)][columns].mean().to_frame().T
    return pd.concat([means, own], ignore_index=True)


def point_means(dataset: str, subset: pd.DataFrame, moral: pd.DataFrame) -> pd.DataFrame:
    """Means over the seeds of the methods without a fairness-strength parameter."""
    columns = [g for g, _ in GAPS] + ["AUC"]
    frames = {m: moral[moral["dataset"] == dataset] if m == "MORAL" else subset[subset["model"] == m] for m in POINTS}
    return pd.DataFrame({m: f[columns].mean() for m, f in frames.items() if not f.empty}).T


def draw_frontier(ax, xs: np.ndarray, ys: np.ndarray, color: str, linewidth: float, zorder: int, marker: str | None = None) -> None:
    """The frontier as a line, with a white halo at crossings and its ends marked."""
    halo = [path_effects.withStroke(linewidth=linewidth + 1.1, foreground="white")]
    ax.plot(xs, ys, color=color, linewidth=linewidth, solid_capstyle="round", solid_joinstyle="round", path_effects=halo, zorder=zorder)
    if marker:
        ax.scatter(xs[[0, -1]], ys[[0, -1]], color=color, marker=marker, s=22, edgecolor="white", linewidth=0.4, zorder=zorder)


def set_log_ticks(ax, low: float, high: float) -> None:
    ax.set_xscale("log")
    ax.set_xlim(low, high)
    ticks = [t for t in TICKS if low <= t <= high]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())


def build(datasets: list[str], name: str, panel_height: float) -> None:
    _style.use_paper_style()
    base = _with_aggregates(_load.baselines(datasets=datasets), datasets)
    moral = _moral_frame(datasets)
    model = WEIGHTED_TARGET_MODEL
    fig, axes = plt.subplots(len(datasets), len(GAPS), figsize=(_style.TEXT_WIDTH, panel_height * len(datasets) + 0.75), squeeze=False, sharey="row", layout="constrained")
    for row, dataset in enumerate(datasets):
        subset = base[base["dataset"] == dataset]
        raw = subset[subset["model"] == model]
        ours = swept(dataset, f"{model}-NF", raw)
        baselines = {m: swept(dataset, m, subset[subset["model"] == m]) for m in SWEPT}
        points = point_means(dataset, subset, moral)
        aucs = [points["AUC"], raw["AUC"].mean()]
        for col, (gap, label) in enumerate(GAPS):
            ax = axes[row][col]
            drawn = {}
            for method, curve in {"ours": ours, **baselines}.items():
                if not curve.empty:
                    keep = frontier(curve[gap].to_numpy(), curve["AUC"].to_numpy())
                    drawn[method] = curve[gap].to_numpy()[keep], curve["AUC"].to_numpy()[keep]
            for method, color in SWEPT.items():
                if method in drawn:
                    draw_frontier(ax, *drawn[method], color=color, linewidth=1.25, zorder=3, marker=MARKERS[method])
            if "ours" in drawn:
                draw_frontier(ax, *drawn["ours"], color=OURS_COLOR, linewidth=2.2, zorder=5)
                ax.scatter(*drawn["ours"], color=OURS_COLOR, s=13, edgecolor="white", linewidth=0.5, zorder=6)
            for method, means in points.iterrows():
                ax.scatter(means[gap], means["AUC"], facecolor="white", edgecolor=FAIR_COLOR, marker=MARKERS[method], s=24, linewidth=0.8, zorder=4)
            ax.scatter(raw[gap].mean(), raw["AUC"].mean(), color=FAMILY_COLORS["base"], marker=MARKERS[model], s=30, edgecolor="white", linewidth=0.5, zorder=7)
            values = np.concatenate([xs for xs, _ in drawn.values()] + [points[gap].to_numpy(), [raw[gap].mean()]])
            aucs += [pd.Series(ys) for _, ys in drawn.values()]
            set_log_ticks(ax, values[values > 0].min() / 1.25, values.max() * 1.25)
            if row == len(datasets) - 1:
                ax.set_xlabel(label)
            if col == 0:
                ax.set_ylabel(f"{DATASET_LABELS.get(dataset, dataset)}\nAUC")
        aucs = np.concatenate([np.atleast_1d(a) for a in aucs])
        margin = 0.07 * (aucs.max() - aucs.min()) + 0.002
        axes[row][0].set_ylim(aucs.min() - margin, aucs.max() + margin)
    handles = [
        plt.Line2D([], [], color=OURS_COLOR, linewidth=2.2, marker="o", markersize=3.6, markeredgecolor="white", markeredgewidth=0.5, label=rf"{model}-$\widetilde{{NF}}$"),
        plt.Line2D([], [], color=FAMILY_COLORS["base"], marker=MARKERS[model], linestyle="none", markersize=5, label=model),
    ]
    handles += [plt.Line2D([], [], color=color, linewidth=1.25, marker=MARKERS[m], markersize=4.5, label=m) for m, color in SWEPT.items()]
    handles += [plt.Line2D([], [], markerfacecolor="white", markeredgecolor=FAIR_COLOR, markeredgewidth=0.8, linestyle="none", marker=MARKERS[m], markersize=4.8, label=m) for m in POINTS]
    fig.legend(handles=handles, loc="outside upper center", ncol=5, fontsize=7)
    _style.save(fig, name)
    print("palette:", _style.check_palette({"ours": OURS_COLOR, "base": FAMILY_COLORS["base"], **SWEPT}) or "OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--panel-height", type=float, default=1.45)
    parser.add_argument("--name", default="fig8_pareto")
    args = parser.parse_args()
    build(args.datasets, args.name, args.panel_height)


if __name__ == "__main__":
    main()
