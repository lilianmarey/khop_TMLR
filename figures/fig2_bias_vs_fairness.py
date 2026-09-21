"""Figure 2 -- structural bias against the standard models' k-hop fairness.

For every dataset: the graph's structural bias ``NB^(k)`` alongside the
predictive gap ``NF^(k)`` of each standard link predictor, at every order.  The
dashed horizontal lines are each model's dyadic ``SP`` -- a single scalar for
the whole graph, which is exactly the granularity the k-hop view recovers.

Laid out as the paper's subfigure grid, with the legend carried by one panel.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

import _load
import _style
from _style import BIAS_COLORS, DATASET_LABELS, MARKERS

from khopfair.config import BASE_MODELS, MAIN_DATASETS

#: Panel that carries the shared legend, as in the published figure.
LEGEND_PANEL = 1


def build(
    datasets: list[str],
    columns: int | None = None,
    panel_height: float = 1.85,
    legend_on_top: bool = False,
    name: str = "fig2_bias_vs_fairness",
) -> None:
    _style.use_paper_style()
    base = _load.baselines(datasets=datasets)

    n = len(datasets)
    columns = columns or (3 if n > 4 else 2)
    rows = int(np.ceil(n / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(_style.TEXT_WIDTH, panel_height * rows + (0.3 if legend_on_top else 0)),
        squeeze=False,
        layout="constrained",
    )

    for index, dataset in enumerate(datasets):
        ax = axes[index // columns][index % columns]
        info = _load.meta(dataset)
        K = info["K"]

        ax.plot(
            K,
            [info["NB"][str(k)] for k in K],
            color=BIAS_COLORS["NB"],
            marker="D",  # distinct from every model marker
            linewidth=1.7,
            label=r"$NB^{(k)}$",
            zorder=3,
        )

        subset = base[base["dataset"] == dataset]
        for model in BASE_MODELS:
            model_rows = subset[subset["model"] == model]
            if model_rows.empty:
                continue
            columns_k = [f"NF{k}" for k in K]
            mean = model_rows[columns_k].mean()
            std = model_rows[columns_k].std().fillna(0.0)
            ax.plot(
                K,
                mean.values,
                color=BIAS_COLORS[model],
                marker=MARKERS[model],
                label=rf"{model} $NF^{{(k)}}$",
            )
            ax.fill_between(
                K,
                (mean - std).values,
                (mean + std).values,
                color=BIAS_COLORS[model],
                alpha=0.15,
                linewidth=0,
            )
            ax.axhline(
                model_rows["SP"].mean(),
                color=BIAS_COLORS[model],
                linestyle=(0, (4, 2)),
                linewidth=0.7,
                alpha=0.8,
            )

        ax.set_xlabel("$k$")
        ax.set_ylabel("disparity")
        ax.set_xticks(K)
        ax.margins(x=0.04)
        _style.panel_caption(ax, index, DATASET_LABELS.get(dataset, dataset))

        if index == min(LEGEND_PANEL, n - 1):
            handles, labels = ax.get_legend_handles_labels()
            handles.append(
                plt.Line2D([], [], color=_style.MUTED, linestyle=(0, (4, 2)),
                           linewidth=0.7)
            )
            labels.append(r"$SP$")
            if legend_on_top:
                fig.legend(handles, labels, loc="outside upper center",
                           ncol=len(labels), fontsize=7)
            else:
                ax.legend(handles, labels, loc="upper right", fontsize=6.5)

    for index in range(n, rows * columns):
        axes[index // columns][index % columns].axis("off")

    _style.save(fig, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--columns", type=int, default=None)
    parser.add_argument("--panel-height", type=float, default=1.85)
    parser.add_argument("--legend-on-top", action="store_true")
    parser.add_argument("--name", default="fig2_bias_vs_fairness")
    args = parser.parse_args()
    build(args.datasets, args.columns, args.panel_height, args.legend_on_top, args.name)


if __name__ == "__main__":
    main()
