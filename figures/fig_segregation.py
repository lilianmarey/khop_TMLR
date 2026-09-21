"""Figure 7 -- segregated nodes under fair edge additions.

Reads ``results/<dataset>/seed_*/segregation/<model>.csv`` written by
``experiments/run_segregation.py``.  One row per link predictor, one column per
dataset; each panel shows how many nodes stop being segregated (all neighbours
in one group) as edges are added -- a drop from the starting count, which
differs by seed.  Column titles give the mean starting count.

Lines are means over seeds, bands span the minimum and maximum.

The paper shows GCN and SAGE only (``--models GCN SAGE --name fig7_segregation``):
N2V ranks first the pairs of low-degree nodes, which are the segregated ones, so
its "most probable" pairs reach them without any fairness criterion.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

import _style
from _style import DATASET_LABELS

from khopfair.config import RESULTS_DIR

DATASETS = ["polblogs", "facebook", "pokec", "citeseer"]
MODELS = ["GCN", "SAGE"]

STRATEGIES = {
    "top": ("most probable", _style.MUTED, "--", None),
    "dyadic": ("most probable inter-group (dyadic)", _style.BLUE, "-", "o"),
    "khop": (r"greedy $\widetilde{NF}$ ($k$-hop)", _style.ORANGE, "-", "s"),
    "khop_inter": (r"greedy $\widetilde{NF}$, inter-group only ($k$-hop)", _style.PURPLE, "-", "^"),
    "khop_likely": (r"greedy $\widetilde{NF}$, inter-group, score $\geq 0.9$ ($k$-hop)", _style.GREEN, "-", "D"),
}


def load(dataset: str, model: str) -> pd.DataFrame:
    frames = [
        pd.read_csv(path)
        for path in sorted((RESULTS_DIR / dataset).glob(f"seed_*/segregation/{model}.csv"))
    ]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build(
    datasets: list[str], models: list[str], name: str, row_height: float = 1.45
) -> None:
    _style.use_paper_style()
    fig, axes = plt.subplots(
        len(models),
        len(datasets),
        figsize=(_style.TEXT_WIDTH, row_height * len(models) + 0.45),
        squeeze=False,
        layout="constrained",
    )
    for col, dataset in enumerate(datasets):
        starts = []
        for row, model in enumerate(models):
            ax = axes[row][col]
            frame = load(dataset, model)
            if frame.empty:
                ax.text(0.5, 0.5, "no results", ha="center", va="center",
                        transform=ax.transAxes, color=_style.MUTED)
                continue
            n_seeds = frame["seed"].nunique()
            starts.append(frame[frame["step"] == 0]["segregated"].mean())
            for strategy, (legend, color, style, marker) in STRATEGIES.items():
                subset = frame[frame["strategy"] == strategy]
                if subset.empty:
                    continue
                wide = subset.pivot(index="step", columns="seed", values="segregated")
                # a greedy that runs out of candidates stops early: carry its
                # last value forward
                wide = (wide.iloc[0] - wide).ffill()
                ax.plot(
                    wide.index,
                    wide.mean(axis=1),
                    color=color,
                    linestyle=style,
                    marker=marker,
                    markevery=25,
                    markersize=3.2,
                    label=legend,
                )
                ax.fill_between(
                    wide.index,
                    wide.min(axis=1),
                    wide.max(axis=1),
                    color=color,
                    alpha=0.15,
                    linewidth=0,
                )
            ax.set_xticks([0, 25, 50, 75, 100])
            if n_seeds != 10:
                ax.text(0.03, 0.95, f"{n_seeds} seeds", transform=ax.transAxes,
                        va="top", fontsize=6, color=_style.MUTED)
            if row == len(models) - 1:
                ax.set_xlabel("edges added")
            if col == 0:
                # the row label alone: a two-line label overlaps its neighbour
                # in the compact layout used by the paper
                ax.set_ylabel(model)
        label = DATASET_LABELS.get(dataset, dataset)
        if starts:
            label += f" ({sum(starts) / len(starts):,.0f} segregated)"
        axes[0][col].set_title(label, fontsize=7.5)

    fig.supylabel("nodes no longer segregated", fontsize=7.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, fontsize=7)
    _style.save(fig, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--models", nargs="*", default=MODELS)
    parser.add_argument("--row-height", type=float, default=1.45)
    parser.add_argument("--name", default="fig7_segregation")
    args = parser.parse_args()
    build(args.datasets, args.models, args.name, args.row_height)


if __name__ == "__main__":
    main()
