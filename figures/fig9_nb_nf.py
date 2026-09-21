"""Figure (appendix) -- predictive gap against structural bias, all distances.

One point per (dataset, standard predictor, order k): the structural bias
``NB^(k)`` of the graph against the mean gap ``NF^(k)`` of the predictor.
Colour encodes the dataset and the marker the predictor; the pooled Pearson
and Spearman correlations are printed in the panel.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import _load
import _style
from _style import DATASET_LABELS, MARKERS

from khopfair.config import BASE_MODELS, MAIN_DATASETS

DATASET_COLORS = dict(
    zip(MAIN_DATASETS, [_style.BLUE, _style.ORANGE, _style.GREEN, _style.PURPLE, _style.VERMILLION])
)


def points(datasets: list[str]) -> pd.DataFrame:
    base = _load.baselines(datasets=datasets)
    rows = []
    for dataset in datasets:
        meta = _load.meta(dataset)
        for model in BASE_MODELS:
            frame = base[(base["dataset"] == dataset) & (base["model"] == model)]
            for k in meta["K"]:
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "k": int(k),
                        "NB": meta["NB"][str(k)],
                        "NF": frame[f"NF{k}"].mean(),
                    }
                )
    return pd.DataFrame(rows)


def build(datasets: list[str], name: str) -> None:
    _style.use_paper_style()
    frame = points(datasets)
    fig, ax = plt.subplots(figsize=(3.6, 3.5), layout="constrained")
    for (dataset, model), group in frame.groupby(["dataset", "model"]):
        ax.scatter(
            group["NB"], group["NF"],
            color=DATASET_COLORS.get(dataset, _style.MUTED),
            marker=MARKERS.get(model, "o"),
            s=18, edgecolor="white", linewidth=0.4, zorder=3,
        )
    upper = max(frame["NB"].max(), frame["NF"].max()) * 1.05
    ax.plot([0, upper], [0, upper], color=_style.MUTED, linewidth=0.8, linestyle=":")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel(r"structural bias $NB^{(k)}$")
    ax.set_ylabel(r"predictive gap $NF^{(k)}$")

    r, _ = pearsonr(frame["NB"], frame["NF"])
    rho, _ = spearmanr(frame["NB"], frame["NF"])
    ax.text(
        0.03, 0.97, f"Pearson $r$ = {r:.2f}\nSpearman $\\rho$ = {rho:.2f}\n$n$ = {len(frame)}",
        transform=ax.transAxes, va="top", fontsize=7,
    )

    handles = [
        plt.Line2D([], [], linestyle="none", marker="o", markersize=5,
                   color=DATASET_COLORS[d], label=DATASET_LABELS.get(d, d))
        for d in datasets
    ] + [
        plt.Line2D([], [], linestyle="none", marker=MARKERS[m], markersize=5,
                   color=_style.MUTED, label=m)
        for m in BASE_MODELS
    ]
    fig.legend(handles=handles, loc="outside lower center", fontsize=6.5, ncol=4)
    _style.save(fig, name)
    print(f"pooled Pearson {r:.3f}, Spearman {rho:.3f}, slope {np.polyfit(frame['NB'], frame['NF'], 1)[0]:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--name", default="fig9_nb_nf")
    args = parser.parse_args()
    build(args.datasets, args.name)


if __name__ == "__main__":
    main()
