"""Figure 6 -- AUC against the aggregated k-hop gap NF~.

One panel per dataset. Fairness-aware baselines and standard predictors are
points; the post-processed predictors are curves over the alpha grid (one
point per alpha, mean over seeds), with the alpha chosen on the validation
split drawn as a larger marker: k-hop post-processing on NF~ (orange) and
post-processing on statistical parity with the same machinery (grey), the
dyadic baseline. Lower right is better.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

import _load
import _style
from _style import DATASET_LABELS, FAMILY_COLORS, MARKERS
from tables import _processed, _with_aggregates

from khopfair.config import BASE_MODELS, FAIRNESS_BASELINES, MAIN_DATASETS, WEIGHTED_TARGET_MODEL

SP_COLOR = _style.MUTED


def build(datasets: list[str], models: list[str], columns: int, name: str,
          panel_height: float) -> None:
    _style.use_paper_style()
    base = _with_aggregates(_load.baselines(datasets=datasets), datasets)
    weighted = _with_aggregates(_load.weighted(datasets=datasets), datasets)
    dyadic = _with_aggregates(_load.dyadic_post(datasets=datasets), datasets)

    rows_n = int(np.ceil(len(datasets) / columns))
    fig, axes = plt.subplots(
        rows_n, columns,
        figsize=(_style.TEXT_WIDTH, panel_height * rows_n + 0.4),
        squeeze=False, layout="constrained",
    )
    for index, dataset in enumerate(datasets):
        ax = axes[index // columns][index % columns]
        subset = base[base["dataset"] == dataset]
        means = subset.groupby("model")[["AUC", "NF_weighted"]].mean()
        for model, row in means.iterrows():
            family = "base" if model in BASE_MODELS else "fair"
            if family == "base" and model not in models:
                continue
            ax.scatter(row["NF_weighted"], row["AUC"], color=FAMILY_COLORS[family],
                       marker=MARKERS.get(model, "o"), s=30, edgecolor="white",
                       linewidth=0.5, zorder=3)

        for model in models:
            for frame, method, color in (
                (dyadic, "dyadic", SP_COLOR),
                (weighted, "aggregated", FAMILY_COLORS["ours"]),
            ):
                curve = frame[(frame["dataset"] == dataset) & (frame["model"] == model)]
                if curve.empty:
                    continue
                grid = curve.groupby("alpha")[["AUC", "NF_weighted"]].mean().sort_index()
                start = means.loc[model]
                xs = [start["NF_weighted"]] + list(grid["NF_weighted"])
                ys = [start["AUC"]] + list(grid["AUC"])
                ax.plot(xs[1:], ys[1:], color=color, linewidth=0.9, zorder=2)
                ax.scatter(grid["NF_weighted"], grid["AUC"], color=color, s=6, zorder=2)
                chosen = _processed(frame, base, dataset, model, method=method)
                if not chosen.empty:
                    ax.scatter(chosen["NF_weighted"].mean(), chosen["AUC"].mean(),
                               color=color, marker=MARKERS.get(model, "o"), s=42,
                               edgecolor=_style.INK, linewidth=0.6, zorder=4)

        ax.set_title(DATASET_LABELS.get(dataset, dataset), fontsize=8)
        ax.set_xlabel(r"$\widetilde{NF}$")
        # at most three ticks, in scientific notation for tiny gaps (Facebook),
        # so that the labels of these narrow panels never overlap
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
        ax.xaxis.get_offset_text().set_fontsize(6)
        if index % columns == 0:
            ax.set_ylabel("AUC")
    for index in range(len(datasets), rows_n * columns):
        axes[index // columns][index % columns].axis("off")

    handles = [
        plt.Line2D([], [], linestyle="none", marker=MARKERS[m], markersize=5,
                   color=FAMILY_COLORS["base"], label=m)
        for m in models
    ] + [
        plt.Line2D([], [], linestyle="none", marker=MARKERS[m], markersize=5,
                   color=FAMILY_COLORS["fair"], label=m)
        for m in FAIRNESS_BASELINES
    ] + [
        plt.Line2D([], [], color=FAMILY_COLORS["ours"], marker="o", markersize=3,
                   label=r"post-processing on $\widetilde{NF}$ ($\alpha$ grid)"),
        plt.Line2D([], [], color=SP_COLOR, marker="o", markersize=3,
                   label=r"post-processing on SP ($\alpha$ grid)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=5, fontsize=6.5)
    _style.save(fig, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--models", nargs="*", default=[WEIGHTED_TARGET_MODEL])
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--panel-height", type=float, default=1.9)
    parser.add_argument("--name", default="fig8_pareto")
    args = parser.parse_args()
    build(args.datasets, args.models, args.columns, args.name, args.panel_height)


if __name__ == "__main__":
    main()
