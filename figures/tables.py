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


def _cell(mean: float, std: float, digits: int = 3, bold: bool = False) -> str:
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "-"
    head = _num(mean, digits)
    if bold:
        head = f"\\textbf{{{head}}}"
    return f"{head}\\,{{\\scriptsize$\\pm${_num(std, digits)}}}"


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

    records = []
    for dataset in datasets:
        subset = base[base["dataset"] == dataset]

        for name in FAIRNESS_BASELINES + [model]:
            rows = subset[subset["model"] == name]
            if rows.empty:
                continue
            records.append({"dataset": dataset, "model": name, "rows": rows})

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
            lines.append(f"{record['model']} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table1_compact(
    datasets: list[str],
    baselines: list[str] | None = None,
    models: list[str] | None = None,
    with_dyadic: bool = True,
) -> str:
    """Compact Table 1: AUC, NF_mean and NF_weighted only, no std.

    Models are rows and datasets are column groups, so the whole comparison
    fits in a few lines. ``baselines`` are listed first; each model of
    ``models`` is then listed with its versions post-processed on SP (if
    ``with_dyadic``) and on NF~. The main text uses the fairness-aware
    baselines and GCN; the appendix compares the three standard predictors.
    """
    baselines = FAIRNESS_BASELINES if baselines is None else baselines
    models = [WEIGHTED_TARGET_MODEL] if models is None else models
    base = _with_aggregates(_load.baselines(datasets=datasets), datasets)
    weighted = _with_aggregates(_load.weighted(datasets=datasets), datasets)
    dyadic_frame = _dyadic_frame(datasets) if with_dyadic else None
    metrics = ["AUC", "NF_mean", "NF_weighted"]
    order = list(baselines)
    for m in models:
        order += [m, _dyadic(m), _ours(m)] if with_dyadic else [m, _ours(m)]

    means: dict[tuple[str, str], pd.Series] = {}
    for dataset in datasets:
        subset = base[base["dataset"] == dataset]
        for model in list(baselines) + list(models):
            rows = subset[subset["model"] == model]
            if not rows.empty:
                means[(dataset, model)] = rows[metrics].mean()
        for model in models:
            processed = _processed(weighted, base, dataset, model)
            if not processed.empty:
                means[(dataset, _ours(model))] = processed[metrics].mean()
            if with_dyadic:
                dyadic = _processed(dyadic_frame, base, dataset, model, method="dyadic")
                if not dyadic.empty:
                    means[(dataset, _dyadic(model))] = dyadic[metrics].mean()

    def short(value: float) -> str:
        text = _num(value, 3)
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
        lines.append(f"{model} & " + " & ".join(cells) + " \\\\")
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
        subset = base[(base["dataset"] == dataset) & base["model"].isin(FAIRNESS_BASELINES)]
        for column, label in (("NF_mean", "$\\overline{NF}$"), ("NF_weighted", "$\\widetilde{NF}$")):
            best_name = subset.groupby("model")[column].mean().idxmin()
            best = subset[subset["model"] == best_name]
            diff_best, p_best = paired(ours, best, column)
            diff_sp, p_sp = paired(ours, dyadic, column) if not dyadic.empty else (float("nan"),) * 2
            name = f"\\textit{{{dataset.capitalize()}}}" if column == "NF_mean" else ""
            lines.append(
                f"{name} & {label} & {best_name} & {_num(diff_best, 3)} & {p_best:.3f} & "
                f"{_num(diff_sp, 3)} & {p_sp:.3f} \\\\"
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=MAIN_DATASETS)
    parser.add_argument("--tables", nargs="*", default=["1", "1c", "1m", "2", "3", "4", "5"])
    parser.add_argument(
        "--model",
        default=DYADIC_TABLE_MODEL,
        help="base model whose post-processing effects Table 2 reports",
    )
    args = parser.parse_args()

    builders = {
        "1": lambda: table1(args.datasets),
        "1c": lambda: table1_compact(args.datasets),
        "1m": lambda: table1_compact(
            args.datasets, baselines=[], models=WEIGHTED_MODELS, with_dyadic=False
        ),
        "2": lambda: table2(args.datasets, args.model),
        "3": table3,
        "4": lambda: table4(args.datasets),
        "5": table5,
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
