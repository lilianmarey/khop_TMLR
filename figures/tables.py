"""LaTeX tables 1, 2 and 3.

* Table 1 -- fairness-aware baselines against a standard predictor
  post-processed on the aggregated objective ``NF~``, per dataset (``1``: full,
  appendix; ``1c``: compact, main text; ``1m``: the three standard predictors
  before and after post-processing, appendix).
* Table 2 -- what per-hop post-processing does to the dyadic metrics.
* Table 3 -- assortativity and ``NB^(k)`` on the toy graphs of Appendix B.
* Table 4 -- paired Wilcoxon tests of the aggregated post-processing against
  the best fairness-aware baseline and against SP post-processing.
* Table 5 -- Section 6.5: nodes that stop being segregated and held-out edges
  recovered after 100 recommendations, with paired Wilcoxon tests of the k-hop
  strategies against the dyadic one.

Post-processed rows use the alpha chosen on the validation split
(``experiments/run_validation.py``). Aggregated gaps cover ``K_2``, the orders
the mitigation acts on (``config.MITIGATION_MIN_K``).

Writes ``.tex`` fragments into ``figures/out/``.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import _load
import _style

from khopfair.config import (
    DYADIC_TABLE_MODEL,
    FAIRNESS_BASELINES,
    MAIN_DATASETS,
    RESULTS_DIR,
    WEIGHTED_MODELS,
    WEIGHTED_TARGET_MODEL,
    mitigation_orders,
)


def _num(value: float, digits: int) -> str:
    """Fixed-point number that never prints as ``-0.00``."""
    text = f"{value:.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def _num_adaptive(value: float, min_digits: int = 3, max_digits: int = 6) -> str:
    """``_num`` with extra digits when ``min_digits`` would print an all-zero
    mantissa for a non-zero value, such as the gaps on Facebook. Only cells that actually need it grow longer.
    """
    digits = min_digits
    while digits < max_digits and value != 0 and round(value, digits) == 0:
        digits += 1
    if round(value, digits) == 0:
        digits = min_digits
    return _num(value, digits)


def _cell(mean: float, std: float, digits: int = 3, bold: bool = False) -> str:
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "-"
    head = _num_adaptive(mean, digits)
    if bold:
        head = f"\\textbf{{{head}}}"
    return f"{head}\\,{{\\scriptsize$\\pm${_num_adaptive(std, digits)}}}"


MODEL_LABELS = {
    "N2V": "N2V",
    "GCN": "GCN",
    "SAGE": "SAGE",
}


def _with_aggregates(frame: pd.DataFrame, datasets: list[str]) -> pd.DataFrame:
    """(Re)compute NF_mean / NF_weighted over K_2, with each dataset's NB."""
    pieces = []
    for dataset in datasets:
        info = _load.meta(dataset)
        orders = mitigation_orders(info["K"])
        nb = {int(k): v for k, v in info["NB"].items()}

        subset = frame[frame["dataset"] == dataset].copy()
        if subset.empty:
            continue
        subset["NF_mean"] = subset[[f"NF{k}" for k in orders]].mean(axis=1)
        # NF~ = sum_k NB^(k) NF^(k) / |K_2|, as in khopfair.metrics.weighted_nf
        subset["NF_weighted"] = (
            sum(nb[k] * subset[f"NF{k}"] for k in orders) / len(orders)
        )
        pieces.append(subset)
    return pd.concat(pieces, ignore_index=True) if pieces else frame


def _ours(model: str) -> str:
    return f"{model}-$\\widetilde{{NF}}$"


def _dyadic(model: str) -> str:
    return f"{model}-SP"


def _processed(frame: pd.DataFrame, base: pd.DataFrame, dataset: str, model: str,
               method: str = "aggregated"):
    """Seeds of ``model`` post-processed (NF~ or SP), at the validated alpha."""
    subset = frame[(frame["dataset"] == dataset) & (frame["model"] == model)]
    if subset.empty:
        return subset
    return _load.select_validated(
        subset, base, method,
        fairness_column="NF_weighted" if method == "aggregated" else "SP",
    )


def _dyadic_frame(datasets: list[str]) -> pd.DataFrame:
    try:
        return _with_aggregates(_load.dyadic_post(datasets=datasets), datasets)
    except FileNotFoundError:
        return pd.DataFrame(columns=["dataset", "model"])


def table1(datasets: list[str], model: str = WEIGHTED_TARGET_MODEL) -> str:
    """Aggregated k-hop fairness against the fairness-aware baselines."""
    # The selection criterion compares the post-processed model against its own
    # un-processed version, so the reference frame needs the aggregate columns
    # too -- they are not part of the raw evaluation output.
    base = _with_aggregates(_load.baselines(datasets=datasets), datasets)
    weighted = _with_aggregates(_load.weighted(datasets=datasets), datasets)
    dyadic_frame = _dyadic_frame(datasets)
    moral = _moral_frame(datasets)

    records = []
    for dataset in datasets:
        subset = base[base["dataset"] == dataset]

        for name in FAIRNESS_BASELINES + [model]:
            rows = subset[subset["model"] == name]
            if rows.empty:
                continue
            records.append({"dataset": dataset, "model": name, "rows": rows})

        moral_rows = moral[moral["dataset"] == dataset] if not moral.empty else moral
        if not moral_rows.empty:
            records.append({"dataset": dataset, "model": "MORAL", "rows": moral_rows})

        dyadic = _processed(dyadic_frame, base, dataset, model, method="dyadic")
        if not dyadic.empty:
            records.append({"dataset": dataset, "model": _dyadic(model), "rows": dyadic})
        processed = _processed(weighted, base, dataset, model)
        if not processed.empty:
            records.append({"dataset": dataset, "model": _ours(model), "rows": processed})

    metrics = ["AUC", "Hits50", "SP", "EO", "NF_mean", "NF_weighted"]
    lower_is_better = {"NF_mean", "NF_weighted"}
    lines = [
        "% Table 1 -- aggregated k-hop fairness (generated by figures/tables.py)",
        "\\begin{tabular}{l" + "c" * len(metrics) + "}",
        "\\toprule",
        "Model & AUC $\\uparrow$ & H@50 $\\uparrow$ & SP $\\downarrow$ & EO $\\downarrow$ "
        "& $\\overline{NF}$ $\\downarrow$ & $\\widetilde{NF}$ $\\downarrow$ \\\\",
    ]
    for dataset in datasets:
        block = [r for r in records if r["dataset"] == dataset]
        if not block:
            continue
        best = {
            m: min(r["rows"][m].mean() for r in block if m in r["rows"])
            for m in lower_is_better
        }
        lines.append("\\midrule")
        lines.append(
            f"\\multicolumn{{{len(metrics) + 1}}}{{l}}"
            f"{{\\textit{{{dataset.capitalize()}}}}} \\\\"
        )
        for record in block:
            if record["model"] == model:
                lines.append(f"\\cmidrule(lr){{1-{len(metrics) + 1}}}")
            cells = []
            for m in metrics:
                if m not in record["rows"]:
                    cells.append("-")
                    continue
                mean = record["rows"][m].mean()
                is_best = m in best and round(mean, 3) == round(best[m], 3)
                cells.append(_cell(mean, record["rows"][m].std(), bold=is_best))
            label = "MORAL$^{\\dagger}$" if record["model"] == "MORAL" else record["model"]
            lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table1_compact(
    datasets: list[str],
    baselines: list[str] | None = None,
    models: list[str] | None = None,
    with_dyadic: bool = True,
    include_moral: bool = False,
) -> str:
    """Compact Table 1: AUC, NF_mean and NF_weighted only, no std.

    Models are rows and datasets are column groups, so the whole comparison
    fits in a few lines. ``baselines`` are listed first (MORAL after them,
    if ``include_moral``); each model of ``models`` is then listed with its
    versions post-processed on SP (if ``with_dyadic``) and on NF~. The main
    text uses the fairness-aware baselines and GCN; the appendix compares
    the three standard predictors.
    """
    baselines = FAIRNESS_BASELINES if baselines is None else baselines
    models = [WEIGHTED_TARGET_MODEL] if models is None else models
    base = _with_aggregates(_load.baselines(datasets=datasets), datasets)
    weighted = _with_aggregates(_load.weighted(datasets=datasets), datasets)
    dyadic_frame = _dyadic_frame(datasets) if with_dyadic else None
    moral = _moral_frame(datasets) if include_moral else pd.DataFrame()
    metrics = ["AUC", "NF_mean", "NF_weighted"]
    order = list(baselines) + (["MORAL"] if not moral.empty else [])
    for m in models:
        order += [m, _dyadic(m), _ours(m)] if with_dyadic else [m, _ours(m)]

    means: dict[tuple[str, str], pd.Series] = {}
    for dataset in datasets:
        subset = base[base["dataset"] == dataset]
        for model in list(baselines) + list(models):
            rows = subset[subset["model"] == model]
            if not rows.empty:
                means[(dataset, model)] = rows[metrics].mean()
        if not moral.empty:
            moral_rows = moral[moral["dataset"] == dataset]
            if not moral_rows.empty:
                means[(dataset, "MORAL")] = moral_rows[metrics].mean()
        for model in models:
            processed = _processed(weighted, base, dataset, model)
            if not processed.empty:
                means[(dataset, _ours(model))] = processed[metrics].mean()
            if with_dyadic:
                dyadic = _processed(dyadic_frame, base, dataset, model, method="dyadic")
                if not dyadic.empty:
                    means[(dataset, _dyadic(model))] = dyadic[metrics].mean()

    def short(value: float) -> str:
        text = _num_adaptive(value, 3)
        return text[1:] if text.startswith("0.") else text

    best = {
        (d, m): min(means[(d, x)][m] for x in order if (d, x) in means)
        for d in datasets for m in ("NF_mean", "NF_weighted")
    }
    header_groups = " & ".join(
        f"\\multicolumn{{3}}{{c}}{{{d.capitalize()}}}" for d in datasets
    )
    rules = " ".join(
        f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(datasets))
    )
    sub_header = " & ".join(
        ["AUC", "$\\overline{NF}$", "$\\widetilde{NF}$"] * len(datasets)
    )
    lines = [
        "% Table 1 (compact) -- generated by figures/tables.py",
        "\\begin{tabular}{l" + "ccc" * len(datasets) + "}",
        "\\toprule",
        f" & {header_groups} \\\\",
        rules,
        f"Model & {sub_header} \\\\",
        "\\midrule",
    ]
    for model in order:
        if model in models and (model != order[0]):
            lines.append("\\midrule")
        cells = []
        for d in datasets:
            row = means.get((d, model))
            for m in metrics:
                if row is None:
                    cells.append("-")
                    continue
                text = short(row[m])
                if m in ("NF_mean", "NF_weighted") and round(row[m], 3) == round(best[(d, m)], 3):
                    text = f"\\textbf{{{text}}}"
                cells.append(text)
        label = "MORAL$^{\\dagger}$" if model == "MORAL" else model
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table2(datasets: list[str], model: str) -> str:
    """Effect of per-hop post-processing on AUC and the dyadic metrics."""
    base = _load.baselines(datasets=datasets)
    post = _load.postprocessed(datasets=datasets)
    selected = _load.select_validated(post[post["model"] == model], base, "target")

    reference = base[base["model"] == model].set_index(["dataset", "seed"])
    rows = []
    for (dataset, target_k), group in selected.groupby(["dataset", "target_k"]):
        deltas = []
        for _, row in group.iterrows():
            ref = reference.loc[(dataset, row["seed"])]
            deltas.append(
                {
                    "dNF": row[f"NF{int(target_k)}"] - ref[f"NF{int(target_k)}"],
                    "dAUC": row["AUC"] - ref["AUC"],
                    "dHits": row["Hits50"] - ref["Hits50"],
                    "dSP": row["SP"] - ref["SP"],
                    "dEO": row["EO"] - ref["EO"],
                }
            )
        frame = pd.DataFrame(deltas)
        rows.append(
            {
                "dataset": dataset,
                "k": int(target_k),
                **{
                    column: _cell(frame[column].mean(), frame[column].std(), 3)
                    for column in ("dNF", "dAUC", "dHits", "dSP", "dEO")
                },
            }
        )

    lines = [
        f"% Table 2 -- post-processing effects on the {model} base model "
        "(generated by figures/tables.py)",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Dataset & $k$ & $\\Delta NF^{(k)}$ & $\\Delta \\mathrm{AUC}$ "
        "& $\\Delta \\mathrm{H@50}$ & $\\Delta \\mathrm{SP}$ "
        "& $\\Delta \\mathrm{EO}$ \\\\",
    ]
    previous = None
    for row in sorted(rows, key=lambda r: (datasets.index(r["dataset"]), r["k"])):
        if row["dataset"] != previous:
            lines.append("\\midrule")
            name = f"\\textit{{{row['dataset'].capitalize()}}}"
            previous = row["dataset"]
        else:
            name = ""
        lines.append(
            f"{name} & {row['k']} & {row['dNF']} & {row['dAUC']} "
            f"& {row['dHits']} & {row['dSP']} & {row['dEO']} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table4(datasets: list[str], model: str = WEIGHTED_TARGET_MODEL) -> str:
    """Paired Wilcoxon tests (over seeds) for the aggregated post-processing.

    ``model``-NF~ against (i) the fairness-aware baseline with the lowest mean
    gap on the dataset and (ii) ``model``-SP, for NF_mean and NF_weighted.
    Seeds share their split, so the comparison is paired.
    """
    base = _with_aggregates(_load.baselines(datasets=datasets), datasets)
    moral = _moral_frame(datasets)
    baseline_pool = pd.concat([base, moral], ignore_index=True) if not moral.empty else base
    weighted = _with_aggregates(_load.weighted(datasets=datasets), datasets)
    dyadic_frame = _dyadic_frame(datasets)
    lines = [
        "% Table 4 -- paired Wilcoxon tests (generated by figures/tables.py)",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{vs.\\ best baseline} & "
        "\\multicolumn{2}{c}{vs.\\ " + _dyadic(model) + "} \\\\",
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-7}",
        "Dataset & Gap & baseline & $\\Delta$ & $p$ & $\\Delta$ & $p$ \\\\",
        "\\midrule",
    ]

    def paired(ours: pd.DataFrame, other: pd.DataFrame, column: str):
        joined = ours.set_index("seed")[column].to_frame("ours").join(
            other.set_index("seed")[column].to_frame("other"), how="inner"
        )
        if len(joined) < 2 or (joined["ours"] == joined["other"]).all():
            return float("nan"), float("nan")
        diff = (joined["ours"] - joined["other"]).mean()
        return diff, wilcoxon(joined["ours"], joined["other"]).pvalue

    for dataset in datasets:
        ours = _processed(weighted, base, dataset, model)
        dyadic = _processed(dyadic_frame, base, dataset, model, method="dyadic")
        subset = baseline_pool[
            (baseline_pool["dataset"] == dataset)
            & (baseline_pool["model"].isin(FAIRNESS_BASELINES) | (baseline_pool["model"] == "MORAL"))
        ]
        for column, label in (("NF_mean", "$\\overline{NF}$"), ("NF_weighted", "$\\widetilde{NF}$")):
            best_name = subset.groupby("model")[column].mean().idxmin()
            best = subset[subset["model"] == best_name]
            diff_best, p_best = paired(ours, best, column)
            diff_sp, p_sp = paired(ours, dyadic, column) if not dyadic.empty else (float("nan"),) * 2
            name = f"\\textit{{{dataset.capitalize()}}}" if column == "NF_mean" else ""
            lines.append(
                f"{name} & {label} & {best_name} & {_num_adaptive(diff_best, 3)} & {p_best:.3f} & "
                f"{_num_adaptive(diff_sp, 3)} & {p_sp:.3f} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


SEGREGATION_DATASETS = ["polblogs", "facebook", "pokec", "citeseer"]
SEGREGATION_STRATEGIES = [
    ("dyadic", "Dyadic"),
    ("khop", "$k$-hop"),
    ("khop_inter", "$k$-hop, inter"),
    ("khop_likely", "$k$-hop, likely"),
]


# Structure-aware dyadic and real-method baselines for the segregation experiment, added to
# experiments/run_segregation.py's STRATEGIES.
SEGREGATION_EXTRA_STRATEGIES = [
    ("dyadic", "Dyadic"),
    ("random_inter", "Random inter"),
    ("dyadic_segregated", "Dyadic, segr."),
    ("low_degree", "Dyadic, low deg."),
    ("khop", "$k$-hop"),
    ("sp_post", "SP post."),
    ("nf_post", "$\\widetilde{NF}$ post."),
    ("fair_baseline", "Best fair"),
]


def _table6_block(datasets, models, column: str) -> str:
    final = _segregation_final(datasets, list(models))
    header = " & ".join(label for _, label in SEGREGATION_EXTRA_STRATEGIES)
    n = len(SEGREGATION_EXTRA_STRATEGIES)
    lines = [
        f"% Table 6 ({column}) -- segregation, extra baselines (generated by figures/tables.py)",
        "\\begin{tabular}{ll" + "c" * n + "}",
        "\\toprule",
        f"Dataset & Model & {header} \\\\",
    ]
    for dataset in datasets:
        lines.append("\\midrule")
        for model in models:
            subset = final[(final["dataset"] == dataset) & (final["model"] == model)]
            if subset.empty:
                continue
            cells = []
            for strategy, _ in SEGREGATION_EXTRA_STRATEGIES:
                rows = subset[subset["strategy"] == strategy]
                cells.append(f"{rows[column].mean():.1f}" if not rows.empty else "-")
            lines.append(f"{dataset.capitalize()} & {model} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table6(datasets: list[str] = SEGREGATION_DATASETS,
           models: list[str] = ("GCN", "SAGE")) -> str:
    """Structure-aware dyadic and real-method baselines (nodes freed), Section 6.5."""
    return _table6_block(datasets, models, "drop")


def table6b(datasets: list[str] = SEGREGATION_DATASETS,
            models: list[str] = ("GCN", "SAGE")) -> str:
    """Same controls, held-out edges recovered, Section 6.5."""
    return _table6_block(datasets, models, "hits")


def _moral_frame(datasets: list[str]) -> pd.DataFrame:
    # MORAL is not in config.FAIRNESS_BASELINES, so it is read directly
    # rather than through _load.baselines(), which filters by that list.
    frames = []
    for dataset in datasets:
        for path in sorted((RESULTS_DIR / dataset).glob("seed_*/eval/MORAL.csv")):
            df = pd.read_csv(path)
            if not df.empty:
                frames.append(df)
    if not frames:
        return pd.DataFrame()
    return _with_aggregates(pd.concat(frames, ignore_index=True), datasets)


    # MORAL is no longer a standalone table: it is merged into table1 /
    # table1_compact (include_moral=True) so it appears alongside every
    # other baseline, and remains on Figure 4 and the Pareto figure.


def _segregation_final(datasets: list[str], models: list[str]) -> pd.DataFrame:
    rows = []
    for dataset in datasets:
        for model in models:
            for path in sorted((RESULTS_DIR / dataset).glob(f"seed_*/segregation/{model}.csv")):
                frame = pd.read_csv(path)
                for strategy, group in frame.groupby("strategy"):
                    group = group.sort_values("step")
                    rows.append(
                        {
                            "dataset": dataset,
                            "model": model,
                            "seed": int(group["seed"].iloc[0]),
                            "strategy": strategy,
                            "drop": group["segregated"].iloc[0] - group["segregated"].iloc[-1],
                            "hits": group["test_hits"].iloc[-1],
                        }
                    )
    return pd.DataFrame(rows)


def table5(datasets: list[str] = SEGREGATION_DATASETS,
           models: list[str] = ("GCN", "SAGE")) -> str:
    """Section 6.5 in numbers, with paired tests against the dyadic strategy."""
    final = _segregation_final(datasets, list(models))
    header = " & ".join(label for _, label in SEGREGATION_STRATEGIES)
    lines = [
        "% Table 5 -- segregated nodes (generated by figures/tables.py)",
        "\\begin{tabular}{ll" + "c" * (2 * len(SEGREGATION_STRATEGIES)) + "}",
        "\\toprule",
        " & & \\multicolumn{" + str(len(SEGREGATION_STRATEGIES))
        + "}{c}{nodes no longer segregated} & \\multicolumn{"
        + str(len(SEGREGATION_STRATEGIES)) + "}{c}{held-out edges recommended} \\\\",
        "\\cmidrule(lr){3-" + str(2 + len(SEGREGATION_STRATEGIES)) + "} "
        "\\cmidrule(lr){" + str(3 + len(SEGREGATION_STRATEGIES)) + "-"
        + str(2 + 2 * len(SEGREGATION_STRATEGIES)) + "}",
        f"Dataset & Model & {header} & {header} \\\\",
    ]
    for dataset in datasets:
        lines.append("\\midrule")
        for i, model in enumerate(models):
            subset = final[(final["dataset"] == dataset) & (final["model"] == model)]
            if subset.empty:
                continue
            dyadic = subset[subset["strategy"] == "dyadic"].set_index("seed")["drop"]
            drops, hits = [], []
            for strategy, _ in SEGREGATION_STRATEGIES:
                rows = subset[subset["strategy"] == strategy].set_index("seed")
                if rows.empty:
                    drops.append("-")
                    hits.append("-")
                    continue
                text = f"{rows['drop'].mean():.1f}"
                if strategy != "dyadic":
                    joined = rows["drop"].to_frame("x").join(dyadic.to_frame("y"), how="inner")
                    if len(joined) > 1 and not (joined["x"] == joined["y"]).all():
                        pvalue = wilcoxon(joined["x"], joined["y"]).pvalue
                        if pvalue < 0.01:
                            text += "$^{**}$"
                        elif pvalue < 0.05:
                            text += "$^{*}$"
                drops.append(text)
                hits.append(f"{rows['hits'].mean():.1f}")
            name = f"\\textit{{{dataset.capitalize()}}}" if i == 0 else ""
            lines.append(f"{name} & {model} & " + " & ".join(drops + hits) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table3() -> str:
    """Assortativity and NB^(k) on the toy graphs, for growing n."""
    path = RESULTS_DIR / "toy" / "toy_bias.csv"
    if not path.exists():
        return "% run experiments/run_toy.py first"
    frame = pd.read_csv(path)
    largest = frame["n"].max()

    lines = [
        "% Table 3 -- toy graphs of Appendix B",
        f"% values at n = {largest}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Toy graph & $\\rho$ & $NB^{(1)}$ & $NB^{(2)}$ & $NB^{(3)}$ \\\\",
        "\\midrule",
    ]
    for _, row in frame[frame["n"] == largest].iterrows():
        lines.append(
            f"({row['graph']}) & {row['assortativity']:.4f} & {row['NB1']:.4f} "
            f"& {row['NB2']:.4f} & {row['NB3']:.4f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def _short(value: float, digits: int = 3) -> str:
    text = _num_adaptive(float(value), digits)
    return text.replace("0.", ".", 1) if text.startswith(("0.", "-0.")) else text


def _label(dataset: str) -> str:
    return dataset.capitalize()


def table_null(datasets: list[str]) -> str:
    """Constant, random and GCN scores at every target hop (Appendix D)."""
    frame = pd.read_csv(RESULTS_DIR / "composition_nf.csv")
    means = frame.groupby(["dataset", "k", "model"])[["NB", "NF", "NF_sf", "NF_comp"]].mean()
    models = ["constant", "random", "GCN"]
    lines = [
        "% reference predictors (generated by figures/tables.py)",
        "\\begin{tabular}{lcc" + "ccc" * len(models) + "}",
        "\\toprule",
        " & & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{m if m == 'GCN' else m.capitalize()}}}" for m in models) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{4 + 3 * i}-{6 + 3 * i}}}" for i in range(len(models))),
        "Dataset & $k$ & $NB^{(k)}$ & " + " & ".join(["$NF^{(k)}$ & $NF^{(k)}_{\\mathrm{sf}}$ & $NF^{(k)}_{\\mathrm{c}}$"] * len(models)) + " \\\\",
        "\\midrule",
    ]
    for dataset in datasets:
        for i, k in enumerate(_load.meta(dataset)["target_k"]):
            nb = means.loc[(dataset, k, "GCN"), "NB"]
            cells = [_label(dataset) if i == 0 else "", str(k), _short(nb)]
            for model in models:
                row = means.loc[(dataset, k, model)]
                cells += [_short(row["NF"]), _short(row["NF_sf"]), _short(row["NF_comp"])]
            lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_composition(datasets: list[str]) -> str:
    """Per dataset and predictor: raw, scale-free and composition-controlled gaps."""
    frame = pd.read_csv(RESULTS_DIR / "composition_nf.csv")
    frame = frame[frame["model"].isin(["N2V", "GCN", "SAGE"])]
    means = frame.groupby(["dataset", "model", "k"], as_index=False)[["NB", "NF", "NF_sf", "NF_comp"]].mean()
    lines = [
        "% composition control (generated by figures/tables.py)",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        " & & & \\multicolumn{3}{c}{Pearson $r$ with $NB^{(k)}$} & & & \\\\",
        "\\cmidrule(lr){4-6}",
        "Dataset & Predictor & orders & $NF^{(k)}$ & $NF^{(k)}_{\\mathrm{sf}}$ & $NF^{(k)}_{\\mathrm{c}}$ "
        "& median ratio & $\\ge 0.9\\,NB^{(k)}$ & mean $NF^{(k)}_{\\mathrm{c}}$ \\\\",
        "\\midrule",
    ]
    for dataset in datasets:
        for i, model in enumerate(["N2V", "GCN", "SAGE"]):
            d = means[(means["dataset"] == dataset) & (means["model"] == model)]
            ratio = d["NF_sf"] / d["NB"]
            correlation = [np.corrcoef(d["NB"], d[c])[0, 1] for c in ("NF", "NF_sf", "NF_comp")]
            lines.append(
                f"{_label(dataset) if i == 0 else ''} & {model} & {len(d)} & "
                + " & ".join(f"{r:.2f}" for r in correlation)
                + f" & {ratio.median():.2f} & {int((ratio >= 0.9).sum())}/{len(d)} & {_short(d['NF_comp'].mean())} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_moral(datasets: list[str]) -> str:
    """MORAL against GCN and against GCN on MORAL's rank-derived score scale."""
    by_k = pd.read_csv(RESULTS_DIR / "composition_nf.csv")
    by_k = by_k.groupby(["dataset", "seed", "model"], as_index=False)[["NF", "NF_sf"]].mean()
    by_k = by_k.groupby(["dataset", "model"])[["NF", "NF_sf"]].mean()
    summary = pd.read_csv(RESULTS_DIR / "composition_summary.csv")
    summary = summary.groupby(["dataset", "model"])[["AUC", "SP"]].mean()
    models = ["GCN", "GCN_rank", "MORAL"]
    labels = "GCN & rank & MORAL"
    lines = [
        "% MORAL on a common score scale (generated by figures/tables.py)",
        "\\begin{tabular}{lcc" + "ccc" * 3 + "}",
        "\\toprule",
        " & \\multicolumn{2}{c}{AUC} & \\multicolumn{3}{c}{$\\overline{NF}$} & "
        "\\multicolumn{3}{c}{$\\overline{NF}_{\\mathrm{sf}}$} & \\multicolumn{3}{c}{SP} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-6} \\cmidrule(lr){7-9} \\cmidrule(lr){10-12}",
        f"Dataset & GCN & MORAL & {labels} & {labels} & {labels} \\\\",
        "\\midrule",
    ]
    for dataset in datasets:
        cells = [_label(dataset), _short(summary.loc[(dataset, "GCN"), "AUC"]), _short(summary.loc[(dataset, "MORAL"), "AUC"])]
        cells += [_short(by_k.loc[(dataset, m), "NF"]) for m in models]
        cells += [_short(by_k.loc[(dataset, m), "NF_sf"]) for m in models]
        cells += [_short(summary.loc[(dataset, m), "SP"]) for m in models]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def _scale_frame() -> pd.DataFrame:
    baselines = pd.read_csv(RESULTS_DIR / "composition_nf.csv")
    baselines = baselines[baselines["model"].isin([*FAIRNESS_BASELINES, "MORAL"])]
    post = pd.read_csv(RESULTS_DIR / "scale_postprocessed.csv")
    frame = pd.concat([baselines, post], ignore_index=True)
    return frame.groupby(["dataset", "seed", "model"], as_index=False)[["NF", "NF_sf", "NF_comp", "mean_score"]].mean()


def table_scale(datasets: list[str]) -> str:
    """Scale-free gap and mean score of every method, averaged over K_2."""
    frame = _scale_frame().groupby(["dataset", "model"])[["NF_sf", "mean_score"]].mean()
    methods = [*FAIRNESS_BASELINES, "MORAL", "GCN", "GCN-SP", "GCN-NF"]
    labels = {"GCN-NF": "GCN-$\\widetilde{NF}$", "MORAL": "MORAL$^{\\dagger}$"}
    lines = [
        "% scale-free gaps (generated by figures/tables.py)",
        "\\begin{tabular}{l" + "cc" * len(datasets) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{_label(d)}}}" for d in datasets) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(datasets))),
        "Model & " + " & ".join(["$\\overline{NF}_{\\mathrm{sf}}$ & $\\bar\\phi$"] * len(datasets)) + " \\\\",
        "\\midrule",
    ]
    best = {d: min(frame.loc[(d, m), "NF_sf"] for m in methods) for d in datasets}
    for method in methods:
        if method == "GCN":
            lines.append("\\midrule")
        cells = []
        for d in datasets:
            value = frame.loc[(d, method), "NF_sf"]
            text = _short(value)
            cells += [f"\\textbf{{{text}}}" if value == best[d] else text, _short(frame.loc[(d, method), "mean_score"])]
        lines.append(f"{labels.get(method, method)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_matched(datasets: list[str]) -> str:
    """NF~ of each baseline against GCN-NF~ at an alpha reaching the same utility."""
    base = _with_aggregates(_load.baselines(datasets=datasets), datasets)
    moral = _moral_frame(datasets)
    pool = pd.concat([base, moral], ignore_index=True)
    grid = _with_aggregates(_load.weighted(datasets=datasets), datasets)
    grid = grid[grid["model"] == WEIGHTED_TARGET_MODEL]
    grid = grid.groupby(["dataset", "alpha"], as_index=False)[["AUC", "Hits50", "NF_weighted"]].mean()
    means = pool.groupby(["dataset", "model"])[["AUC", "Hits50", "NF_weighted"]].mean()
    names = [*FAIRNESS_BASELINES, "MORAL"]
    lines = [
        "% matched utility (generated by figures/tables.py)",
        "\\begin{tabular}{ll" + "c" * len(datasets) + "}",
        "\\toprule",
        "Utility & Baseline & " + " & ".join(_label(d) for d in datasets) + " \\\\",
    ]
    for utility, title in (("AUC", "AUC"), ("Hits50", "H@50")):
        lines.append("\\midrule")
        for i, name in enumerate(names):
            cells = []
            for d in datasets:
                row = means.loc[(d, name)]
                feasible = grid[(grid["dataset"] == d) & (grid[utility] >= row[utility])]
                if feasible.empty:
                    cells.append(f"{_short(row['NF_weighted'])} / --")
                else:
                    cells.append(f"{_short(row['NF_weighted'])} / {_short(feasible['NF_weighted'].min())}")
            label = "MORAL$^{\\dagger}$" if name == "MORAL" else name
            lines.append(f"{title if i == 0 else ''} & {label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_crosshop(datasets: list[str]) -> str:
    """Random against targeted edges, and correlations on levels against steps."""
    pairs = pd.read_csv(RESULTS_DIR / "crosshop_pairs.csv")
    lines = [
        "% cross-order coupling (generated by figures/tables.py)",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{Random against targeted edges} & \\multicolumn{3}{c}{Correlation with the targeted bias} \\\\",
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
        "Dataset & pairs & same sign & targeted larger & median ratio & median $|r|$, levels & median $|r|$, steps & significant on both \\\\",
        "\\midrule",
    ]
    for d in datasets:
        t = pairs[pairs["dataset"] == d]
        levels = int(t["significant_level"].sum())
        both = int((t["significant_level"] & t["significant_step"]).sum())
        lines.append(
            f"{_label(d)} & {len(t)} & {int(t['same_sign'].sum())} & {int(t['targeted_larger'].sum())} & "
            f"{t['ratio'].median() * 100:.0f}\\% & {t['r_level'].abs().median():.2f} & {t['r_step'].abs().median():.2f} & {both}/{levels} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_leak(datasets: list[str], model: str = "GCN") -> str:
    """Relative change of every reported NF^(k') after correcting one target hop."""
    base = _load.baselines(datasets=datasets)
    selected = _load.select_validated(_load.postprocessed(datasets=datasets), base, "target")
    selected = selected[selected["model"] == model]
    reference = base[base["model"] == model].set_index(["dataset", "seed"])
    lines = [
        "% reported gaps after per-hop post-processing (generated by figures/tables.py)",
        "\\begin{tabular}{lcc" + "c" * 5 + "}",
        "\\toprule",
        "Dataset & target $k$ & $NF^{(k)}$ & " + " & ".join(f"$NF^{{({i})}}$" for i in range(1, 6)) + " \\\\",
        "\\midrule",
    ]
    for d in datasets:
        for i, target in enumerate(_load.meta(d)["target_k"]):
            group = selected[(selected["dataset"] == d) & (selected["target_k"] == target)]

            def change(k):
                before = reference.loc[[(d, s) for s in group["seed"]], f"NF{k}"].mean()
                return (group[f"NF{k}"].mean() - before) / before * 100

            cells = [
                (f"{change(k):+.1f}\\%" if abs(change(k)) >= 0.05 else "0.0\\%") if k < target else ""
                for k in range(1, 6)
            ]
            lines.append(f"{_label(d) if i == 0 else ''} & {target} & {change(target):+.1f}\\% & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_heldout(datasets: list[str]) -> str:
    """Corrections fitted on half of the k-hop pairs, read on the other half."""
    frames = [pd.read_csv(p) for d in datasets for p in sorted((RESULTS_DIR / d).glob("seed_*/post_heldout/GCN.csv"))]
    held = pd.concat(frames, ignore_index=True)
    baselines = pd.read_csv(RESULTS_DIR / "heldout_baselines.csv")
    lines = [
        "% held-out k-hop pairs, GCN (generated by figures/tables.py)",
        "\\begin{tabular}{lccccccccc}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{$NF^{(k)}$ on the held-out half} & \\multicolumn{2}{c}{gap closed by the offset} & \\multicolumn{2}{c}{AUC} \\\\",
        "\\cmidrule(lr){3-6} \\cmidrule(lr){7-8} \\cmidrule(lr){9-10}",
        "Dataset & $k$ & GCN & full & offset & best baseline & held-out & fitted & full & offset \\\\",
        "\\midrule",
    ]
    for d in datasets:
        for i, k in enumerate(_load.meta(d)["target_k"]):
            g = held[(held["dataset"] == d) & (held["k"] == k)]
            b = baselines[(baselines["dataset"] == d) & (baselines["k"] == k)].groupby("model")["NF_eval"].mean()
            closed_eval = (1 - g["NF_offset_eval_after"].mean() / g["NF_eval_before"].mean()) * 100
            closed_fit = (1 - g["NF_offset_fit_after"].mean() / g["NF_fit_before"].mean()) * 100
            lines.append(
                f"{_label(d) if i == 0 else ''} & {k} & {_short(g['NF_eval_before'].mean())} & {_short(g['NF_eval_after'].mean())} & "
                f"{_short(g['NF_offset_eval_after'].mean())} & {_short(b.min())} ({b.idxmin()}) & {closed_eval:.0f}\\% & {closed_fit:.0f}\\% & "
                f"{_short(g['AUC'].mean())} & {_short(g['offset_AUC'].mean())} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_min_size(datasets: list[str]) -> str:
    """NB^(k) and the GCN gap restricted to nodes with enough k-hop neighbours."""
    frame = pd.read_csv(RESULTS_DIR / "min_size_sensitivity.csv")
    lines = [
        "% small neighbourhoods (generated by figures/tables.py)",
        "\\begin{tabular}{lccccccccc}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{$NB^{(k)}$} & \\multicolumn{4}{c}{GCN $NF^{(k)}$} \\\\",
        "\\cmidrule(lr){3-6} \\cmidrule(lr){7-10}",
        "Dataset & $k$ & all & $\\ge 5$ & $\\ge 10$ & 95\\% interval & all & $\\ge 5$ & $\\ge 10$ & 95\\% interval \\\\",
        "\\midrule",
    ]
    for d in datasets:
        rows = frame[frame["dataset"] == d]
        for i, (_, row) in enumerate(rows.iterrows()):
            mark = "$^{*}$" if row["target"] else ""

            def interval(name):
                return f"[{_short(row[name + '_low'])}, {_short(row[name + '_high'])}]" if row["target"] else ""

            lines.append(
                f"{_label(d) if i == 0 else ''} & {int(row['k'])}{mark} & {_short(row['NB_1'])} & {_short(row['NB_5'])} & {_short(row['NB_10'])} & {interval('NB')} & "
                f"{_short(row['NF_1'])} & {_short(row['NF_5'])} & {_short(row['NF_10'])} & {interval('NF')} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_endpoints(datasets: list[str] = SEGREGATION_DATASETS) -> str:
    """Top-100 recommendations of every fairness-aware baseline, read directly."""
    frame = pd.read_csv(RESULTS_DIR / "segregation_endpoints.csv")
    frame = frame[frame["model"] == "GCN"]
    names = [("dyadic", "Dyadic proxy")] + [(f"baseline_{n}", n) for n in (*FAIRNESS_BASELINES, "MORAL")]
    columns = ["freed", "hits", "inter", "both_diverse"]
    means = frame.groupby(["dataset", "strategy"])[columns].mean()
    lines = [
        "% baselines' own recommendations (generated by figures/tables.py)",
        "\\begin{tabular}{l" + "cccc" * len(datasets) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{_label(d)}}}" for d in datasets) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(datasets))),
        "Method & " + " & ".join(["fr. & h.o. & int. & div."] * len(datasets)) + " \\\\",
        "\\midrule",
    ]
    for strategy, label in names:
        cells = []
        for d in datasets:
            row = means.loc[(d, strategy)]
            cells += [f"{row['freed']:.1f}", f"{row['hits']:.1f}", f"{row['inter'] * 100:.0f}", f"{row['both_diverse'] * 100:.0f}"]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        if strategy == "dyadic":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_budget(datasets: list[str], budget: int = 10) -> str:
    """Recommendations with a fixed budget per node."""
    frame = pd.read_csv(RESULTS_DIR / "recommendation_budget.csv")
    frame = frame[frame["budget"] == budget]
    means = frame.groupby(["dataset", "model"])[["NF_rank", "reach"]].mean()
    methods = ["random", "GCN", "GCN-SP", "GCN-NF", "SAGE", "SAGE-SP", "SAGE-NF"]
    labels = {"GCN-NF": "GCN-$\\widetilde{NF}$", "SAGE-NF": "SAGE-$\\widetilde{NF}$", "random": "Random"}
    lines = [
        "% fixed budget per node (generated by figures/tables.py)",
        "\\begin{tabular}{l" + "cc" * len(datasets) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{_label(d)}}}" for d in datasets) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(datasets))),
        "Model & " + " & ".join(["gap & reach"] * len(datasets)) + " \\\\",
        "\\midrule",
    ]
    for method in methods:
        if method in ("GCN", "SAGE"):
            lines.append("\\midrule")
        cells = []
        for d in datasets:
            row = means.loc[(d, method)]
            cells += [_short(row["NF_rank"]), _short(row["reach"], 2)]
        lines.append(f"{labels.get(method, method)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_auc_group(datasets: list[str]) -> str:
    """AUC on the test pairs touching each group, before and after correction."""
    frame = pd.read_csv(RESULTS_DIR / "auc_by_group.csv")
    means = frame.groupby(["dataset", "group", "model"])["AUC"].mean()
    sizes = frame.groupby(["dataset", "group"])["group_size"].first()
    lines = [
        "% utility by group (generated by figures/tables.py)",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Dataset & group (size) & GCN & GCN-$\\widetilde{NF}$ & difference \\\\",
        "\\midrule",
    ]
    for d in datasets:
        for i, group in enumerate(sorted(sizes.loc[d].index)):
            before, after = means.loc[(d, group, "GCN")], means.loc[(d, group, "GCN-NF")]
            lines.append(
                f"{_label(d) if i == 0 else ''} & {group} ({sizes.loc[(d, group)]:,}) & {_short(before)} & {_short(after)} & {_short(after - before)} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--tables", nargs="*", default=[
        "1", "1c", "1m", "2", "3", "4", "5", "moral", "scale",
        "matched", "leak", "heldout", "budget", "aucgroup",
    ])
    parser.add_argument(
        "--model",
        default=DYADIC_TABLE_MODEL,
        help="base model whose post-processing effects Table 2 reports",
    )
    args = parser.parse_args()

    builders = {
        "1": lambda: table1(args.datasets),
        "1c": lambda: table1_compact(args.datasets, include_moral=True),
        "1m": lambda: table1_compact(
            args.datasets, baselines=[], models=WEIGHTED_MODELS, with_dyadic=False
        ),
        "2": lambda: table2(args.datasets, args.model),
        "3": table3,
        "4": lambda: table4(args.datasets),
        "5": table5,
        "6": table6,
        "6b": table6b,
        "null": lambda: table_null(args.datasets),
        "composition": lambda: table_composition(args.datasets),
        "moral": lambda: table_moral(args.datasets),
        "scale": lambda: table_scale(args.datasets),
        "matched": lambda: table_matched(args.datasets),
        "crosshop": lambda: table_crosshop(args.datasets),
        "leak": lambda: table_leak(args.datasets),
        "heldout": lambda: table_heldout(args.datasets),
        "minsize": lambda: table_min_size(args.datasets),
        "endpoints": table_endpoints,
        "budget": lambda: table_budget(args.datasets),
        "aucgroup": lambda: table_auc_group(args.datasets),
    }
    for key in args.tables:
        content = builders[key]()
        path = _style.output_path(f"table{key}.tex")
        path.write_text(content + "\n")
        print(f"wrote {path}\n")
        print(content)
        print()


if __name__ == "__main__":
    main()
