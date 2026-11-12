"""Figure 24 -- utility of the recommendations over candidate pairs.

Two rows, one column per graph, for one standard predictor before and after
post-processing on NF~ and on SP:

* top: share of held-out edges among the recommendations as the budget per
  node grows, with the lists of Figure 5, and a random list;
* bottom: held-out edges among the most probable pairs over all non-edges of
  the training graph, as pairs are added one at a time (no result on
  Synthetic).

Reads ``results/recommendation_budget.csv`` and the segregation results.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

import _style
from _style import DATASET_LABELS, MARKERS
from fig_reach import REACH_COLORS

from khopfair.config import MAIN_DATASETS, RESULTS_DIR

# Strategy of the segregation runs holding each version of the predictor.
GLOBAL_STRATEGIES = {"top": ("base", "s"), "sp_post": ("sp", "x"), "nf_post": ("nf", "o")}


def precision_panel(ax, budget: pd.DataFrame, model: str) -> None:
    per_budget = budget.pivot_table(index="budget", columns=["model", "seed"], values="precision")
    budgets = per_budget.index.to_numpy()
    ax.plot(budgets, per_budget["random"].mean(axis=1), color=_style.INK, linestyle=":", linewidth=1.1, label="random lists")
    for name, family, marker, legend in (
        (model, "base", MARKERS[model], model),
        (f"{model}-SP", "sp", "x", f"{model}-SP"),
        (f"{model}-NF", "nf", "o", rf"{model}-$\widetilde{{NF}}$"),
    ):
        ax.plot(budgets, per_budget[name].mean(axis=1), color=REACH_COLORS[family], marker=marker, markersize=3.4, linewidth=1.5, label=legend)
    ax.set_xscale("log")
    ax.set_xticks(budgets, [str(b) for b in budgets], fontsize=6)
    ax.minorticks_off()
    ax.set_ylim(bottom=0)


def global_panel(ax, dataset: str, model: str) -> None:
    frames = [pd.read_csv(p) for p in sorted((RESULTS_DIR / dataset).glob(f"seed_*/segregation/{model}.csv"))]
    frame = pd.concat(frames, ignore_index=True)
    for strategy, (family, marker) in GLOBAL_STRATEGIES.items():
        wide = frame[frame["strategy"] == strategy].pivot(index="step", columns="seed", values="test_hits").ffill()
        ax.plot(wide.index, wide.mean(axis=1), color=REACH_COLORS[family], marker=marker, markevery=25, markersize=3.2, linewidth=1.2)
    ax.set_xticks([0, 50, 100])
    ax.tick_params(axis="x", labelsize=6)
    ax.set_ylim(bottom=0)


def build(model: str, name: str, row_height: float = 0.95) -> None:
    _style.use_paper_style()
    budget = pd.read_csv(RESULTS_DIR / "recommendation_budget.csv")
    datasets = MAIN_DATASETS
    fig, axes = plt.subplots(2, len(datasets), figsize=(_style.TEXT_WIDTH, row_height * 2 + 0.6), squeeze=False, layout="constrained")
    for col, dataset in enumerate(datasets):
        precision_panel(axes[0][col], budget[budget["dataset"] == dataset], model)
        axes[0][col].set_title(DATASET_LABELS.get(dataset, dataset), fontsize=7.5)
        axes[0][col].set_xlabel("budget per node", labelpad=1)
    axes[0][0].set_ylabel("share of held-out\nedges in the lists", fontsize=7)
    for col, dataset in enumerate(datasets[:-1]):
        global_panel(axes[1][col], dataset, model)
        axes[1][col].set_xlabel("edges added (global)", labelpad=1)
    axes[1][0].set_ylabel("held-out edges\nrecommended", fontsize=7)
    axes[1][-1].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, fontsize=6.5)
    _style.save(fig, name)
    print("palette:", _style.check_palette(REACH_COLORS) or "OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="GCN")
    parser.add_argument("--name", default=None)
    parser.add_argument("--row-height", type=float, default=0.95)
    args = parser.parse_args()
    build(args.model, args.name or f"fig_utility_{args.model}", args.row_height)


if __name__ == "__main__":
    main()
