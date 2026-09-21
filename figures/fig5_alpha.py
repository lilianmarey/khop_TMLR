"""Figure 5 -- sensitivity to the fidelity coefficient alpha.

Two stacked panels sharing the alpha axis: predictive performance on top, the
targeted k-hop gap below.  The published version put both on one pair of axes
with two y-scales; two panels on a common x carry the same reading (where the
curves bend, and at which alpha) without the distortion a second y-scale
introduces. The dashed line marks the alpha chosen on the validation split,
the most frequent choice over the seeds.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

import _load
import _style
from _style import BIAS_COLORS, DATASET_LABELS

from khopfair.config import ALPHA_FIGURE


def build(dataset: str, model: str) -> None:
    _style.use_paper_style()
    post = _load.postprocessed(datasets=[dataset])
    post = post[post["model"] == model]
    targets = _load.meta(dataset)["target_k"]
    chosen = _load.chosen_alpha("target", [dataset])
    chosen = chosen[chosen["model"] == model]

    fig, axes = plt.subplots(
        2,
        len(targets),
        figsize=(_style.TEXT_WIDTH, 3.0),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )

    for column, k in enumerate(targets):
        subset = post[post["target_k"] == k]
        grouped = subset.groupby("alpha")
        alphas = sorted(subset["alpha"].unique())

        auc_mean = grouped["AUC"].mean().reindex(alphas)
        auc_std = grouped["AUC"].std().reindex(alphas).fillna(0.0)
        nf_mean = grouped[f"NF{k}"].mean().reindex(alphas)
        nf_std = grouped[f"NF{k}"].std().reindex(alphas).fillna(0.0)

        top, bottom = axes[0][column], axes[1][column]

        top.plot(alphas, auc_mean.values, color=BIAS_COLORS["GCN"], marker="o")
        top.fill_between(
            alphas,
            (auc_mean - auc_std).values,
            (auc_mean + auc_std).values,
            color=BIAS_COLORS["GCN"],
            alpha=0.15,
            linewidth=0,
        )
        _style.panel_caption(top, column, f"$k = {k}$", below=False)

        bottom.plot(alphas, nf_mean.values, color=BIAS_COLORS["NB"], marker="s")
        bottom.fill_between(
            alphas,
            (nf_mean - nf_std).values,
            (nf_mean + nf_std).values,
            color=BIAS_COLORS["NB"],
            alpha=0.15,
            linewidth=0,
        )
        bottom.set_xscale("log")
        bottom.set_xlabel(r"$\alpha$")

        # alpha chosen on the validation split, most frequent over the seeds
        picks = chosen[chosen["target_k"] == k]["alpha"]
        if not picks.empty:
            modal = picks.round(12).mode().iloc[0]
            for ax in (top, bottom):
                ax.axvline(modal, color=_style.MUTED, linestyle="--", linewidth=0.8)

        if column == 0:
            top.set_ylabel("AUC")
            bottom.set_ylabel(r"$NF^{(k)}$")

    fig.suptitle(
        f"{DATASET_LABELS.get(dataset, dataset)} - {model}", fontsize=8
    )
    _style.save(fig, "fig5_alpha")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=ALPHA_FIGURE[0])
    parser.add_argument("--model", default=ALPHA_FIGURE[1])
    args = parser.parse_args()
    build(args.dataset, args.model)


if __name__ == "__main__":
    main()
