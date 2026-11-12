"""Figure 5 -- sanity check of the metric on segregated nodes.

Two rows, one column per graph, for the same standard predictor:

* top: share of segregated nodes reached as the budget per node grows, for the
  predictor before and after post-processing, and a random list;
* bottom: nodes freed from segregation as edges are added one at a time, under
  a global budget (no result on Synthetic: its slot holds the legend).

Reads ``results/recommendation_budget.csv`` and the segregation results.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

import _style
from _style import DATASET_LABELS, MARKERS

from khopfair.config import MAIN_DATASETS, RESULTS_DIR

SP_COLOR = "#444444"
REACH_COLORS = {"base": _style.BLUE, "sp": SP_COLOR, "nf": _style.ORANGE}
GLOBAL_STRATEGIES = {
    "khop": (r"greedy $\widetilde{NF}$", _style.VERMILLION, "-", "s"),
    "khop_inter": (r"greedy $\widetilde{NF}$, inter-group", _style.PURPLE, "-", "D"),
    "dyadic": ("dyadic proxy", _style.BLUE, "-", "s"),
    "nf_post": (r"MODEL-$\widetilde{NF}$, top pairs", _style.ORANGE, "--", "o"),
    "sp_post": ("MODEL-SP, top pairs", SP_COLOR, "--", "x"),
}


def reach_panel(ax, budget: pd.DataFrame, model: str) -> None:
    per_budget = budget.pivot_table(index="budget", columns=["model", "seed"], values="reach")
    budgets = per_budget.index.to_numpy()
    ax.plot(budgets, per_budget["random"].mean(axis=1), color=_style.INK, linestyle=":", linewidth=1.1, label="random lists")
    for name, color, marker, legend in (
        (model, REACH_COLORS["base"], MARKERS[model], model),
        (f"{model}-SP", REACH_COLORS["sp"], "x", f"{model}-SP"),
        (f"{model}-NF", REACH_COLORS["nf"], "o", rf"{model}-$\widetilde{{NF}}$"),
    ):
        ax.plot(budgets, per_budget[name].mean(axis=1), color=color, marker=marker, markersize=3.4, linewidth=1.5, label=legend)
    ax.set_xscale("log")
    ax.set_xticks(budgets, [str(b) for b in budgets], fontsize=6)
    ax.minorticks_off()
    ax.set_ylim(0, 1.03)


def global_panel(ax, dataset: str, model: str) -> list:
    frames = [pd.read_csv(p) for p in sorted((RESULTS_DIR / dataset).glob(f"seed_*/segregation/{model}.csv"))]
    frame = pd.concat(frames, ignore_index=True)
    handles = []
    for strategy, (legend, color, style, marker) in GLOBAL_STRATEGIES.items():
        subset = frame[frame["strategy"] == strategy]
        wide = subset.pivot(index="step", columns="seed", values="segregated")
        wide = (wide.iloc[0] - wide).ffill()
        line, = ax.plot(wide.index, wide.mean(axis=1), color=color, linestyle=style, marker=marker, markevery=25, markersize=3.2, linewidth=1.2, label=legend.replace("MODEL", model))
        handles.append(line)
    ax.set_xticks([0, 50, 100])
    ax.tick_params(axis="x", labelsize=6)
    ax.set_ylim(bottom=0)
    return handles


def build(model: str, name: str, row_height: float = 0.95) -> None:
    _style.use_paper_style()
    budget = pd.read_csv(RESULTS_DIR / "recommendation_budget.csv")
    datasets = MAIN_DATASETS
    fig, axes = plt.subplots(2, len(datasets), figsize=(_style.TEXT_WIDTH, row_height * 2 + 0.6), squeeze=False, layout="constrained")
    for col, dataset in enumerate(datasets):
        reach_panel(axes[0][col], budget[budget["dataset"] == dataset], model)
        axes[0][col].set_title(DATASET_LABELS.get(dataset, dataset), fontsize=7.5)
        axes[0][col].set_xlabel("budget per node", labelpad=1)
    axes[0][0].set_ylabel("segregated nodes\nreached", fontsize=7)

    global_handles = []
    for col, dataset in enumerate(datasets[:-1]):
        global_handles = global_panel(axes[1][col], dataset, model) or global_handles
        axes[1][col].set_xlabel("edges added (global)", labelpad=1)
    axes[1][0].set_ylabel("nodes no longer\nsegregated", fontsize=7)
    axes[1][-1].axis("off")
    legend = axes[1][-1].legend(handles=global_handles, loc="center left", bbox_to_anchor=(-0.18, 0.5), fontsize=5.6, frameon=False, handlelength=2.0, borderaxespad=0, handletextpad=0.5, labelspacing=0.3)
    legend.set_in_layout(False)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, fontsize=6.5)
    _style.save(fig, name)
    print("reach palette:", _style.check_palette(REACH_COLORS) or "OK")
    print("global palette:", _style.check_palette({k: v[1] for k, v in GLOBAL_STRATEGIES.items()}) or "OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="GCN")
    parser.add_argument("--name", default=None)
    parser.add_argument("--row-height", type=float, default=0.95)
    args = parser.parse_args()
    build(args.model, args.name or f"fig_reach_{args.model}", args.row_height)


if __name__ == "__main__":
    main()
