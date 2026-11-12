"""Figure 3 -- how mitigating one hop moves the others.

Each row is a target order whose bias the rewiring procedure minimises; each
column is the order whose trajectory is measured.  Cells are Pearson
correlations between the two bias trajectories over the edge-addition run;
correlations that are not significant at the 1% level are left blank.  The
cell of the targeted order itself is outlined.

Diverging palette with a neutral midpoint: the sign is the message (a hop is
either dragged along or pushed the other way), so a single-hue ramp would hide
it.  Every cell also carries its value, so the figure does not rest on colour
alone.

With ``--delta``, cells show instead the relative change of each ``NB^(k')``
between the start and the end of the edge additions, which a correlation
between two trending series does not convey.

Two layouts:

* ``grid``: one panel per dataset, in rows of ``--columns`` (appendix);
* ``stacked``: every dataset but the last stacked in a left column, the last
  one on the right.  Meant for two two-row matrices next to a square one
  (Polblogs and Facebook against Citeseer), which keeps the figure short.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy.stats import pearsonr

import _load  # noqa: F401  (puts the repository root on sys.path)
import _style
from _style import DATASET_LABELS

from khopfair.config import MAIN_DATASETS, RESULTS_DIR

SIGNIFICANCE = 0.01
#: A target hop is only reported if the procedure found enough improving edges
#: for its trajectory to carry a correlation; with five or six points a Pearson
#: coefficient is noise.
MIN_ITERATIONS = 10
#: Colour of the cells whose correlation is not significant.
BLANK = "#f2f2f2"
CELL_FONT_SIZE = 5.5


def correlations(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    trace = pd.read_csv(RESULTS_DIR / dataset / "rewiring.csv")
    orders = sorted(trace["k"].unique())

    rows, pvalues = {}, {}
    for target_k, group in trace.groupby("target_k"):
        wide = group.pivot_table(index="iteration", columns="k", values="NB")
        if len(wide) < MIN_ITERATIONS:
            continue
        # Only keep targets where the procedure actually reduced the bias.
        if wide[target_k].iloc[0] <= wide[target_k].iloc[-1]:
            continue

        row, prow = {}, {}
        for k in orders:
            if wide[k].std() == 0:
                row[k], prow[k] = 0.0, 1.0
                continue
            r, p = pearsonr(wide[target_k], wide[k])
            row[k], prow[k] = r, p
        rows[target_k] = row
        pvalues[target_k] = prow

    return pd.DataFrame(rows).T, pd.DataFrame(pvalues).T


def relative_changes(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Relative change of NB^(k') over each kept target's run (same filter)."""
    trace = pd.read_csv(RESULTS_DIR / dataset / "rewiring.csv")
    orders = sorted(trace["k"].unique())
    corr, _ = correlations(dataset)
    rows = {}
    for target_k in corr.index:
        group = trace[trace["target_k"] == target_k]
        wide = group.pivot_table(index="iteration", columns="k", values="NB")
        start, end = wide.iloc[0], wide.iloc[-1]
        rows[target_k] = {
            k: (end[k] - start[k]) / start[k] if start[k] > 0 else 0.0 for k in orders
        }
    changes = pd.DataFrame(rows).T
    # every change is "significant": the mask keeps all cells
    return changes, pd.DataFrame(0.0, index=changes.index, columns=changes.columns)


def _percent_label(value: float) -> str:
    return f"{100 * value:+.0f}".replace("-", "\u2212")


def _cell_label(value: float) -> str:
    text = f"{value:.2f}"
    if text in ("1.00", "-1.00"):
        # "-1.00" does not fit in a cell; +-1 needs no decimals anyway.
        text = text[:-3]
    if text.startswith("0."):
        text = text[1:]
    elif text.startswith("-0."):
        text = "-" + text[2:]
    return text.replace("-", "−")


def draw_panel(ax, dataset: str, index: int, xlabel: bool = True, delta: bool = False,
               cell_font: float = CELL_FONT_SIZE):
    """Draw one correlation (or relative-change) matrix; returns the mesh."""
    corr, pvals = relative_changes(dataset) if delta else correlations(dataset)
    if corr.empty:
        ax.axis("off")
        return None

    values = corr.values
    significant = (pvals < SIGNIFICANCE).values
    shown = np.ma.masked_array(values, mask=~significant)
    n_rows, n_cols = values.shape

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(BLANK)
    mesh = ax.pcolormesh(
        np.arange(n_cols + 1),
        np.arange(n_rows + 1),
        shown,
        cmap=cmap,
        vmin=-1,
        vmax=1,
        edgecolors="white",
        linewidth=0.8,
    )

    columns = list(corr.columns)
    for i, target in enumerate(corr.index):
        for j in range(n_cols):
            if not significant[i, j]:
                continue
            value = values[i, j]
            ax.text(
                j + 0.5,
                i + 0.5,
                _percent_label(value) if delta else _cell_label(value),
                ha="center",
                va="center",
                fontsize=cell_font,
                color="white" if abs(value) > 0.6 else _style.INK,
            )
        if target in columns:
            ax.add_patch(
                Rectangle(
                    (columns.index(target), i),
                    1,
                    1,
                    fill=False,
                    edgecolor=_style.INK,
                    linewidth=1.0,
                    zorder=3,
                )
            )

    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels([str(k) for k in columns], fontsize=6.5)
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels([rf"$NB^{{({k})}}$" for k in corr.index], fontsize=6.5)
    ax.tick_params(length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    if xlabel:
        ax.set_xlabel("$k$", fontsize=7, labelpad=1)
    ax.set_title(
        f"({_style.PANEL_LETTERS[index]}) {DATASET_LABELS.get(dataset, dataset)}",
        fontsize=8,
        pad=3,
    )
    return mesh


def _colorbar(fig, mesh, axes, shrink: float = 0.85, delta: bool = False) -> None:
    bar = fig.colorbar(mesh, ax=axes, shrink=shrink, aspect=18, pad=0.02)
    if delta:
        bar.set_label(r"relative change of $NB^{(k)}$", fontsize=7)
        bar.set_ticks([-1, -0.5, 0, 0.5, 1])
        bar.set_ticklabels(["$\\leq$-100%", "-50%", "0", "+50%", "$\\geq$+100%"])
    else:
        bar.set_label("Pearson $r$", fontsize=7)
        bar.set_ticks([-1, -0.5, 0, 0.5, 1])
    bar.ax.tick_params(labelsize=6.5, length=2)
    bar.outline.set_visible(False)


def build_grid(
    datasets: list[str], columns: int, panel_height: float, name: str,
    delta: bool = False, cell_font: float = CELL_FONT_SIZE,
) -> None:
    rows_n = int(np.ceil(len(datasets) / columns))
    fig, axes = plt.subplots(
        rows_n,
        columns,
        figsize=(_style.TEXT_WIDTH, panel_height * rows_n),
        squeeze=False,
        layout="constrained",
    )
    mesh = None
    for index, dataset in enumerate(datasets):
        mesh = draw_panel(axes[index // columns][index % columns], dataset, index,
                          delta=delta, cell_font=cell_font) or mesh
    for index in range(len(datasets), rows_n * columns):
        axes[index // columns][index % columns].axis("off")
    if mesh is not None:
        _colorbar(fig, mesh, axes.ravel().tolist(), shrink=0.85 / rows_n, delta=delta)
    _style.save(fig, name)


def build_stacked(
    datasets: list[str], width: float, height: float, name: str,
    cell_font: float = CELL_FONT_SIZE, delta: bool = False,
) -> None:
    left, right = datasets[:-1], datasets[-1]
    fig = plt.figure(figsize=(width, height), layout="constrained")
    grid = fig.add_gridspec(len(left), 2, width_ratios=[1, 1])
    axes = []
    mesh = None
    for index, dataset in enumerate(left):
        ax = fig.add_subplot(grid[index, 0])
        mesh = draw_panel(ax, dataset, index, xlabel=index == len(left) - 1,
                          delta=delta, cell_font=cell_font) or mesh
        # Pin the first strip to the top and the last to the bottom, so the
        # left column spans the same height as the square matrix.
        if index == 0:
            ax.set_anchor("N")
        elif index == len(left) - 1:
            ax.set_anchor("S")
        axes.append(ax)
    ax = fig.add_subplot(grid[:, 1])
    mesh = draw_panel(ax, right, len(left), delta=delta, cell_font=cell_font) or mesh
    axes.append(ax)
    if mesh is not None:
        _colorbar(fig, mesh, axes, delta=delta)
    _style.save(fig, name)


def build(
    datasets: list[str],
    columns: int | None = None,
    panel_height: float = 2.3,
    name: str = "fig3_cross_hop",
    layout: str = "grid",
    width: float = 4.0,
    delta: bool = False,
    cell_font: float = CELL_FONT_SIZE,
) -> None:
    _style.use_paper_style()
    available = []
    for dataset in datasets:
        if (RESULTS_DIR / dataset / "rewiring.csv").exists():
            available.append(dataset)
        else:
            print(f"skipping {dataset}: no rewiring.csv")
    if not available:
        return

    if layout == "stacked":
        build_stacked(available, width, panel_height, name, cell_font=cell_font, delta=delta)
    else:
        build_grid(available, columns or min(3, len(available)), panel_height, name,
                   delta=delta, cell_font=cell_font)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--columns", type=int, default=None)
    parser.add_argument("--panel-height", type=float, default=2.3,
                        help="panel height (grid) or figure height (stacked)")
    parser.add_argument("--layout", choices=["grid", "stacked"], default="grid")
    parser.add_argument("--width", type=float, default=4.0,
                        help="figure width, stacked layout only")
    parser.add_argument("--delta", action="store_true",
                        help="relative change of NB instead of correlations")
    parser.add_argument("--cell-font", type=float, default=CELL_FONT_SIZE,
                        help="font size of the cell annotations")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    name = args.name or ("fig3_delta" if args.delta else "fig3_cross_hop")
    build(args.datasets, args.columns, args.panel_height, name,
          args.layout, args.width, args.delta, args.cell_font)


if __name__ == "__main__":
    main()
