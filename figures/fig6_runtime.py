"""Figure 6 -- runtimes.

Left: computing the structural bias ``NB^(k)``, which grows with ``k`` because
of the successive sparse products behind ``A~^(k)``.
Right: 100 minimisation steps of ``l_post^(k)`` at every order k = 1..6,
governed by the number of pairs at exact distance ``k`` (Deezer reaches 86
million pairs at k = 5).

Both panels are square, with the legend on the right,
and both use a log scale: the runtimes span two to three orders of magnitude.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

import _style
from _style import DATASET_LABELS

from khopfair.config import RESULTS_DIR, SCALABILITY_DATASETS

SERIES_COLORS = [
    _style.BLUE,
    _style.ORANGE,
    _style.GREEN,
    _style.PURPLE,
    _style.SKY,
    _style.VERMILLION,
]


def build(datasets: list[str], width: float = 4.9, height: float = 2.25) -> None:
    _style.use_paper_style()
    bias = pd.read_csv(RESULTS_DIR / "timings" / "bias.csv")
    post = pd.read_csv(RESULTS_DIR / "timings" / "postprocessing.csv")

    fig, axes = plt.subplots(
        1, 2, figsize=(width, height), layout="constrained"
    )
    palette = dict(zip(datasets, SERIES_COLORS))

    for ax, frame, title in (
        (axes[0], bias, r"$NB^{(k)}$ computation"),
        (axes[1], post, r"100 steps of $\ell_{post}^{(k)}$"),
    ):
        for dataset in datasets:
            subset = frame[frame["dataset"] == dataset]
            if subset.empty:
                continue
            grouped = subset.groupby("k")["time_s"]
            ks = sorted(subset["k"].unique())
            ax.plot(
                ks,
                grouped.median().reindex(ks).values,
                color=palette[dataset],
                marker="o",
                label=DATASET_LABELS.get(dataset, dataset),
            )
            ax.fill_between(
                ks,
                grouped.min().reindex(ks).values,
                grouped.max().reindex(ks).values,
                color=palette[dataset],
                alpha=0.15,
                linewidth=0,
            )
        ax.set_box_aspect(1)
        ax.set_xticks(range(1, 7))
        ax.set_xlabel("$k$")
        ax.set_ylabel("time (s)")
        _style.panel_caption(ax, 0 if ax is axes[0] else 1, title)

    for ax in axes:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    fig.legend(
        handles=axes[0].get_legend_handles_labels()[0],
        loc="outside right center",
        fontsize=7,
    )
    _style.save(fig, "fig6_runtime")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=SCALABILITY_DATASETS)
    parser.add_argument("--width", type=float, default=4.9)
    parser.add_argument("--height", type=float, default=2.25)
    args = parser.parse_args()
    build(args.datasets, args.width, args.height)


if __name__ == "__main__":
    main()
