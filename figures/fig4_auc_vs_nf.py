"""Figure 4 -- performance/fairness trade-off at the targeted hops.

One panel per (dataset, target hop): AUC against ``NF^(k)``, for the standard
predictors, the fairness-aware baselines, and the post-processed predictors.
An arrow joins each standard model to its post-processed version, so the effect
of the mitigation is read as a displacement rather than as two point clouds.
The star is the hypothetical model that would combine the best AUC and the best
``NF^(k)`` among every point of the panel, post-processed predictors included,
so the distance from our points to the star is read directly.

Standard predictors and baselines whose AUC does not exceed ``MIN_AUC`` are
not drawn.  The post-processed version of every drawn standard predictor is
drawn whatever its AUC: hiding the ones that lose accuracy would hide the cost
of the mitigation.

Colour encodes the model family and the marker encodes the model, so identity
never rests on colour alone.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

import pandas as pd

import _load
import _style
from _style import DATASET_LABELS, FAMILY_COLORS, MARKERS
from tables import _moral_frame

from khopfair.config import BASE_MODELS, FAIRNESS_BASELINES, MAIN_DATASETS

MIN_AUC = 0.65


def build(
    datasets: list[str],
    panel_height: float = 1.75,
    name: str = "fig4_auc_vs_nf",
) -> None:
    _style.use_paper_style()
    base = _load.baselines(datasets=datasets)
    moral = _moral_frame(datasets)
    if not moral.empty:
        base = pd.concat([base, moral], ignore_index=True)
    post = _load.postprocessed(datasets=datasets)
    selected = _load.select_validated(post, base, "target")

    base_mean = (
        base.groupby(["dataset", "model"]).mean(numeric_only=True).reset_index()
    )
    post_mean = (
        selected.groupby(["dataset", "model", "target_k"])
        .mean(numeric_only=True)
        .reset_index()
    )

    rows = []
    for dataset in datasets:
        for k in _load.meta(dataset)["target_k"]:
            rows.append((dataset, k))

    n_columns = 3
    n_rows = int(np.ceil(len(rows) / n_columns))
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(_style.TEXT_WIDTH, panel_height * n_rows + 0.35),
        squeeze=False,
        layout="constrained",
    )

    for index, (dataset, k) in enumerate(rows):
        ax = axes[index // n_columns][index % n_columns]
        column = f"NF{k}"
        subset = base_mean[base_mean["dataset"] == dataset]
        shown = subset[subset["AUC"] > MIN_AUC]

        for _, row in shown.iterrows():
            if row["model"] == "MORAL":
                family = "moral"
            elif row["model"] in BASE_MODELS:
                family = "base"
            else:
                family = "fair"
            ax.scatter(
                row["AUC"],
                row[column],
                color=FAMILY_COLORS[family],
                marker=MARKERS.get(row["model"], "o"),
                s=34,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )

        processed = post_mean[
            (post_mean["dataset"] == dataset) & (post_mean["target_k"] == k)
        ]
        drawn_auc = list(shown["AUC"])
        drawn_nf = list(shown[column])
        for _, row in processed.iterrows():
            origin = shown[shown["model"] == row["model"]]
            if origin.empty:
                continue
            origin = origin.iloc[0]
            drawn_auc.append(row["AUC"])
            drawn_nf.append(row[column])
            ax.annotate(
                "",
                xy=(row["AUC"], row[column]),
                xytext=(origin["AUC"], origin[column]),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=_style.MUTED,
                    linewidth=0.7,
                    shrinkA=3,
                    shrinkB=3,
                ),
                zorder=2,
            )
            ax.scatter(
                row["AUC"],
                row[column],
                color=FAMILY_COLORS["ours"],
                marker=MARKERS.get(row["model"], "o"),
                s=34,
                edgecolor="white",
                linewidth=0.6,
                zorder=4,
            )

        if drawn_auc:
            ax.scatter(
                max(drawn_auc),
                min(drawn_nf),
                color=FAMILY_COLORS["optimum"],
                marker=MARKERS["optimum"],
                s=90,
                edgecolor="white",
                linewidth=0.6,
                zorder=5,
            )

        _style.panel_caption(
            ax,
            index,
            f"{DATASET_LABELS.get(dataset, dataset)} - $k={k}$",
            below=False,
        )
        ax.set_xlabel("AUC")
        ax.set_ylabel(rf"$NF^{{({k})}}$")

    for index in range(len(rows), n_rows * n_columns):
        axes[index // n_columns][index % n_columns].axis("off")

    handles = [
        plt.Line2D(
            [], [], linestyle="none", marker=MARKERS[model], markersize=5,
            color=FAMILY_COLORS["base" if model in BASE_MODELS else "fair"],
            label=model,
        )
        for model in BASE_MODELS + FAIRNESS_BASELINES
    ]
    if not moral.empty:
        handles.append(
            plt.Line2D(
                [], [], linestyle="none", marker=MARKERS["MORAL"], markersize=5,
                color=FAMILY_COLORS["moral"], label="MORAL",
            )
        )
    handles += [
        plt.Line2D(
            [], [], linestyle="none", marker="o", markersize=5,
            color=FAMILY_COLORS["ours"], label="post-processing",
        ),
        plt.Line2D(
            [], [], linestyle="none", marker="*", markersize=8,
            color=FAMILY_COLORS["optimum"], label="optimum (hypothetical)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=6,
        fontsize=7,
    )
    _style.save(fig, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--panel-height", type=float, default=1.75)
    parser.add_argument("--name", default="fig4_auc_vs_nf")
    args = parser.parse_args()
    build(args.datasets, args.panel_height, args.name)


if __name__ == "__main__":
    main()
