"""Appendix figures on structural bias: score scale, edge addition, node filters.

* ``profiles``: raw and scale-free gaps along k, with the reference predictors
  that ignore the graph (Appendix D);
* ``floor``: the scale-free gap against NB^(k), one point per graph, predictor
  and order, the identity being what any constant predictor reaches (Appendix D);
* ``correlations``: the correlation of each gap with NB^(k), per graph and predictor
  (Appendix D);
* ``crosshop``: targeted against random edge addition, and correlations on
  levels against step-wise changes (Appendix F.5);
* ``minsize``: NB^(k) and the gap of GCN over nodes with enough k-hop neighbours
  (Appendix F.5).
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

import _load
import _style
from _style import BIAS_COLORS, DATASET_LABELS, MARKERS

from khopfair.config import MAIN_DATASETS, RESULTS_DIR

PREDICTORS = ["N2V", "GCN", "SAGE"]
DATASET_COLORS = dict(zip(MAIN_DATASETS, [_style.BLUE, _style.ORANGE, _style.GREEN, _style.PURPLE, _style.INK]))
DATASET_MARKERS = dict(zip(MAIN_DATASETS, ["o", "s", "^", "D", "v"]))
FILTERS = {1: ("all nodes", _style.INK, "-", "o"), 5: (r"$\geq 5$ neighbors", _style.ORANGE, "--", "s"), 10: (r"$\geq 10$ neighbors", _style.GREEN, ":", "^")}


def _composition() -> pd.DataFrame:
    frame = pd.read_csv(RESULTS_DIR / "composition_nf.csv")
    return frame.groupby(["dataset", "model", "k"], as_index=False)[["NB", "NF", "NF_sf"]].mean()


def _dataset_handles(datasets) -> list:
    return [
        plt.Line2D([], [], linestyle="none", marker=DATASET_MARKERS[d], markersize=5, color=DATASET_COLORS[d], label=DATASET_LABELS.get(d, d))
        for d in datasets
    ]


def profiles(datasets: list[str], name: str = "figD_profiles") -> None:
    """Raw and scale-free gaps along the distance."""
    frame = _composition()
    rows = [("NF", r"raw gap $NF^{(k)}$"), ("NF_sf", r"scale-free $NF^{(k)}_{\mathrm{sf}}$")]
    fig, axes = plt.subplots(len(rows), len(datasets), figsize=(_style.TEXT_WIDTH, 1.2 * len(rows) + 0.45), squeeze=False, layout="constrained")
    for col, dataset in enumerate(datasets):
        data = frame[frame["dataset"] == dataset]
        for row, (column, label) in enumerate(rows):
            ax = axes[row][col]
            nb = data[data["model"] == "GCN"].sort_values("k")
            ax.plot(nb["k"], nb["NB"], color=BIAS_COLORS["NB"], linewidth=2.0, marker="o", label=r"$NB^{(k)}$", zorder=4)
            for model, style, legend in (("constant", "--", r"constant $h = 0.5$"), ("random", ":", "random scores")):
                ref = data[data["model"] == model].sort_values("k")
                ax.plot(ref["k"], ref[column], color=_style.MUTED, linestyle=style, linewidth=1.1, label=legend, zorder=2)
            for model in PREDICTORS:
                series = data[data["model"] == model].sort_values("k")
                ax.plot(series["k"], series[column], color=BIAS_COLORS[model], marker=MARKERS[model], linewidth=1.1, label=model, zorder=3)
            ax.set_xticks(sorted(nb["k"]))
            ax.set_ylim(bottom=0)
            if row == 0:
                ax.set_title(DATASET_LABELS.get(dataset, dataset), fontsize=7.5)
            if row == len(rows) - 1:
                ax.set_xlabel("$k$")
            if col == 0:
                ax.set_ylabel(label, fontsize=7)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=6, fontsize=7)
    _style.save(fig, name)


def floor(datasets: list[str], name: str = "figD_floor") -> None:
    """NB^(k) as a floor of the scale-free gap: above it, a predictor adds to it."""
    frame = _composition()
    frame = frame[frame["model"].isin(PREDICTORS)]
    fig, ax = plt.subplots(figsize=(3.6, 2.75), layout="constrained")
    for (dataset, model), group in frame.groupby(["dataset", "model"]):
        ax.scatter(group["NB"], group["NF_sf"], color=DATASET_COLORS[dataset], marker=MARKERS[model], s=20, edgecolor="white", linewidth=0.4, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"structural bias $NB^{(k)}$")
    ax.set_ylabel(r"scale-free gap $NF^{(k)}_{\mathrm{sf}}$")
    low, high = 0.004, 1.3
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.plot([low, high], [low, high], color=_style.INK, linewidth=0.9, zorder=2)
    ax.annotate("constant predictors", xy=(0.03, 0.03), xytext=(0.05, 0.009), fontsize=6.5, color=_style.INK,
                arrowprops=dict(arrowstyle="-", color=_style.MUTED, linewidth=0.5))
    # markers carry the predictor here, so the datasets are named by colour patches
    handles = [Patch(color=DATASET_COLORS[d], label=DATASET_LABELS.get(d, d)) for d in datasets] + [
        plt.Line2D([], [], linestyle="none", marker=MARKERS[m], markersize=5, color=_style.MUTED, label=m) for m in PREDICTORS
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=6)
    _style.save(fig, name)


def correlations(datasets: list[str], name: str = "figD_correlations") -> None:
    """Pearson correlation with NB^(k) over the orders of a graph, per predictor."""
    frame = _composition()
    frame = frame[frame["model"].isin(PREDICTORS)]
    panels = [("NF", "raw gap"), ("NF_sf", "scale-free gap")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6, 1.75), sharey=True, layout="constrained")
    for ax, (column, title) in zip(axes, panels):
        ax.axhline(0, color=_style.MUTED, linewidth=0.6, zorder=1)
        for i, dataset in enumerate(datasets):
            for j, model in enumerate(PREDICTORS):
                group = frame[(frame["dataset"] == dataset) & (frame["model"] == model)]
                ax.scatter(i + (j - 1) * 0.2, group["NB"].corr(group[column]), color=BIAS_COLORS[model], marker=MARKERS[model], s=22, edgecolor="white", linewidth=0.4, zorder=3)
        ax.set_xticks(range(len(datasets)), [DATASET_LABELS.get(d, d) for d in datasets], fontsize=6, rotation=25)
        ax.set_title(title, fontsize=7.5)
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].set_ylabel(r"$r$ with $NB^{(k)}$")
    handles = [plt.Line2D([], [], linestyle="none", marker=MARKERS[m], markersize=5, color=BIAS_COLORS[m], label=m) for m in PREDICTORS]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=6.5)
    _style.save(fig, name)


def crosshop(datasets: list[str], name: str = "figF_crosshop") -> None:
    """Targeted against random edges at equal budget; levels against steps."""
    pairs = pd.read_csv(RESULTS_DIR / "crosshop_pairs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.7), layout="constrained")
    for dataset in datasets:
        group = pairs[pairs["dataset"] == dataset]
        style = dict(color=DATASET_COLORS[dataset], marker=DATASET_MARKERS[dataset], s=18, edgecolor="white", linewidth=0.4, zorder=3)
        axes[0].scatter(group["targeted"] * 100, group["random"] * 100, **style)
        axes[1].scatter(group["r_level"].abs(), group["r_step"].abs(), **style)
    ax = axes[0]
    ax.set_xscale("symlog", linthresh=10)
    ax.set_yscale("symlog", linthresh=10)
    limit = max(pairs["targeted"].abs().max(), pairs["random"].abs().max()) * 130
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.plot([-limit, limit], [-limit, limit], color=_style.INK, linewidth=0.9, zorder=2)
    ax.axhline(0, color=_style.MUTED, linewidth=0.6, zorder=1)
    ax.axvline(0, color=_style.MUTED, linewidth=0.6, zorder=1)
    ticks = [-100, -10, 0, 10, 100]
    ax.set_xticks(ticks, [f"{t:+d}%" if t else "0" for t in ticks], fontsize=6)
    ax.set_yticks(ticks, [f"{t:+d}%" if t else "0" for t in ticks], fontsize=6)
    ax.set_xlabel(r"change of $NB^{(k)}$, targeted edges")
    ax.set_ylabel(r"change of $NB^{(k)}$, random edges")
    ax = axes[1]
    ax.plot([0, 1], [0, 1], color=_style.INK, linewidth=0.9, zorder=2)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"$|r|$ on trajectory levels")
    ax.set_ylabel(r"$|r|$ on step-wise changes")
    fig.legend(handles=_dataset_handles(datasets), loc="outside lower center", ncol=5, fontsize=6.5)
    _style.save(fig, name)


def minsize(datasets: list[str], name: str = "figF_min_size") -> None:
    """NB^(k) and the gap of GCN under a minimum k-hop neighbourhood size."""
    frame = pd.read_csv(RESULTS_DIR / "min_size_sensitivity.csv")
    rows = [("NB", r"$NB^{(k)}$"), ("NF", r"GCN $NF^{(k)}$")]
    fig, axes = plt.subplots(len(rows), len(datasets), figsize=(_style.TEXT_WIDTH, 1.25 * len(rows) + 0.45), squeeze=False, layout="constrained")
    for col, dataset in enumerate(datasets):
        data = frame[frame["dataset"] == dataset].sort_values("k")
        for row, (prefix, label) in enumerate(rows):
            ax = axes[row][col]
            for size, (legend, color, style, marker) in FILTERS.items():
                ax.plot(data["k"], data[f"{prefix}_{size}"], color=color, linestyle=style, marker=marker, linewidth=1.2, label=legend, zorder=3)
            target = data[data["target"]]
            ax.errorbar(
                target["k"], target[f"{prefix}_1"],
                yerr=[target[f"{prefix}_1"] - target[f"{prefix}_low"], target[f"{prefix}_high"] - target[f"{prefix}_1"]],
                color=_style.INK, linestyle="none", capsize=2, linewidth=0.7, zorder=2, label="95% interval (target hops)",
            )
            ax.set_xticks(sorted(data["k"]))
            ax.set_ylim(bottom=0)
            if row == 0:
                ax.set_title(DATASET_LABELS.get(dataset, dataset), fontsize=7.5)
            if row == len(rows) - 1:
                ax.set_xlabel("$k$")
            if col == 0:
                ax.set_ylabel(label)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, fontsize=7)
    _style.save(fig, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--figures", nargs="*", default=["profiles", "floor", "correlations", "crosshop", "minsize"])
    args = parser.parse_args()
    _style.use_paper_style()
    builders = {"profiles": profiles, "floor": floor, "correlations": correlations, "crosshop": crosshop, "minsize": minsize}
    for key in args.figures:
        builders[key](args.datasets)
    print("Figure D palette:", _style.check_palette(BIAS_COLORS) or "OK")
    print("dataset palette:", _style.check_palette(DATASET_COLORS) or "OK")
    print("filter palette:", _style.check_palette({k: v[1] for k, v in FILTERS.items()}) or "OK")


if __name__ == "__main__":
    main()
