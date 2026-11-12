"""Checks the numbers and comparisons of the statements added to the revised paper.

    python experiments/check_claims.py

Each claim recomputes its value from ``results/`` and prints PASS or FAIL. The
script exits non-zero if any claim fails, and must pass before the paper is
submitted. Budget claims are skipped until ``recommendation_budget.csv`` exists.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "figures"), str(ROOT / "experiments"), str(ROOT)]

import _load  # noqa: E402
from fig8_pareto import POINTS, SWEPT, frontier, point_means, swept  # noqa: E402
from tables import _dyadic_frame, _moral_frame, _processed, _with_aggregates  # noqa: E402

from khopfair.config import FAIRNESS_BASELINES, MAIN_DATASETS, RESULTS_DIR, mitigation_orders  # noqa: E402

SEGREGATION = ["polblogs", "facebook", "pokec", "citeseer"]
failures = 0


def claim(name: str, condition, detail="") -> None:
    global failures
    ok = bool(condition)
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail != "" else ""))


def near(value: float, expected: float, tolerance: float = 0.0051) -> bool:
    return abs(value - expected) <= tolerance


def wilcoxon_p(a, b) -> float:
    return 1.0 if (np.asarray(a) == np.asarray(b)).all() else wilcoxon(a, b).pvalue


def composition_claims() -> None:
    frame = pd.read_csv(RESULTS_DIR / "composition_nf.csv")
    means = frame.groupby(["dataset", "model", "k"], as_index=False)[["NB", "NF", "NF_sf", "NF_comp", "mean_score"]].mean()
    standard = means[means["model"].isin(["N2V", "GCN", "SAGE"])].copy()
    standard["ratio"] = standard["NF_sf"] / standard["NB"]
    claim("6.1: 63 combinations", len(standard) == 63, len(standard))
    claim("6.1: NF_sf >= NB on 56", (standard["ratio"] >= 1).sum() == 56, (standard["ratio"] >= 1).sum())
    claim("D: NF_sf >= 0.9 NB on 58", (standard["ratio"] >= 0.9).sum() == 58)
    low = standard[standard["ratio"] < 0.9]
    claim("D: the five others at k=3,4 on Polblogs", (low["dataset"] == "polblogs").all() and set(low["k"]) == {3, 4})
    below = standard[standard["ratio"] < 1]
    claim("6.1: exceptions concentrated on Polblogs", (below["dataset"] == "polblogs").sum() == 6, len(below))
    fair = means[means["model"].isin(FAIRNESS_BASELINES)]
    both = (standard["ratio"] >= 0.9).sum() + (fair["NF_sf"] / fair["NB"] >= 0.9).sum()
    claim("D: 195 of 210 with baselines", both == 195 and len(standard) + len(fair) == 210, (both, len(standard) + len(fair)))
    excess = standard["NF_sf"] - standard["NB"]
    claim("6.1: amplification up to 0.61", near(excess.max(), 0.61), round(excess.max(), 3))
    ratios = standard.groupby(["dataset", "model"])["ratio"].median()
    claim("D: median ratio from 1.08 (GCN on Facebook) to 3.53", near(ratios.min(), 1.08) and near(ratios.max(), 3.53) and ratios.idxmin() == ("facebook", "GCN"), ratios.round(2).to_dict())
    above = {d: (int((g["ratio"] > 1).sum()), len(g)) for d, g in standard.groupby("dataset")}
    claim("6.1: NB below the gap on 9/9, 15/15, 9/9, 14/15, 9/15", above == {"pokec": (9, 9), "citeseer": (15, 15), "synthetic": (9, 9), "facebook": (14, 15), "polblogs": (9, 15)}, above)
    tie = standard[(standard["dataset"] == "facebook") & (standard["ratio"] < 1)].iloc[0]
    claim("D: tie for GCN at k=6 on Facebook, 0.059 against 0.060", (tie["model"], tie["k"]) == ("GCN", 6) and near(tie["NF_sf"], 0.059, 0.001) and near(tie["NB"], 0.060, 0.001))
    exceptions = standard[(standard["dataset"] == "polblogs") & (standard["ratio"] < 1)]
    claim("6.1: on Polblogs, NB above at k=3 and k=4 for the three predictors", set(exceptions["k"]) == {3, 4} and exceptions.groupby("k")["model"].nunique().eq(3).all())
    per_seed = frame[frame["model"].isin(["N2V", "GCN", "SAGE"])].assign(excess=lambda f: f["NF_sf"] - f["NB"])
    tests = per_seed.groupby(["dataset", "model", "k"])["excess"].agg(mean="mean", p=lambda e: wilcoxon(e).pvalue).reset_index()
    significant_above = tests[(tests["p"] < 0.05) & (tests["mean"] > 0)]
    significant_below = tests[(tests["p"] < 0.05) & (tests["mean"] < 0)]
    claim("6.1: significantly above NB for 51 of 63", len(significant_above) == 51, len(significant_above))
    claim("D: significantly below for 5, all on Polblogs", len(significant_below) == 5 and (significant_below["dataset"] == "polblogs").all())
    on_facebook = tests[(tests["dataset"] == "facebook") & (tests["model"] == "GCN")]
    claim("D: GCN on Facebook not significant at three of five distances", (on_facebook["p"] >= 0.05).sum() == 3 and len(on_facebook) == 5)
    random_scores = means[means["model"] == "random"].assign(random_excess=lambda f: f["NF_sf"] - f["NB"])
    claim("6.1: random scores within 0.02 of NB", near(random_scores["random_excess"].abs().max(), 0.02), round(random_scores["random_excess"].abs().max(), 4))
    against = standard.assign(excess=excess).merge(random_scores[["dataset", "k", "random_excess"]], on=["dataset", "k"])
    claim("D: learned excess above random for 54 of 63", (against["excess"] > against["random_excess"]).sum() == 54, (against["excess"] > against["random_excess"]).sum())
    constant = means[means["model"] == "constant"]
    claim("D: constant has NF = 0.5 NB and NF_sf = NB",
          np.allclose(constant["NF"], 0.5 * constant["NB"], atol=1e-3) and np.allclose(constant["NF_sf"], constant["NB"], atol=1e-3))
    for k, sf, raw in ((2, (0.94, 0.97), (0.85, 0.97)), (3, (0.51, 0.60), (0.79, 0.87)), (4, (0.93, 0.97), (0.04, 0.35))):
        at_k = standard[standard["k"] == k]
        r_sf = [np.corrcoef(g["NB"], g["NF_sf"])[0, 1] for _, g in at_k.groupby("model")]
        r_raw = [np.corrcoef(g["NB"], g["NF"])[0, 1] for _, g in at_k.groupby("model")]
        claim(f"D: correlations across graphs at k={k}",
              near(min(r_sf), sf[0]) and near(max(r_sf), sf[1]) and near(min(r_raw), raw[0]) and near(max(r_raw), raw[1]),
              [round(x, 2) for x in (*r_sf, *r_raw)])
    for dataset, k, nb, raw, sf in (
        ("polblogs", 4, 0.51, (0.04, 0.07), (0.35, 0.50)),
        ("facebook", 6, 0.06, (0.005, 0.02), (0.06, 0.14)),
        ("pokec", 4, 0.17, (0.03, 0.04), (0.20, 0.35)),
    ):
        g = standard[(standard["dataset"] == dataset) & (standard["k"] == k)]
        claim(f"D: counterexample {dataset} k={k}",
              near(g["NB"].iloc[0], nb) and near(g["NF"].min(), raw[0]) and near(g["NF"].max(), raw[1])
              and near(g["NF_sf"].min(), sf[0]) and near(g["NF_sf"].max(), sf[1]))
    moral = means[means["model"] == "MORAL"]["mean_score"]
    gcn = means[means["model"] == "GCN"]["mean_score"]
    by_order = frame[frame["model"] == "MORAL"].groupby(["dataset", "k"])["mean_score"].mean()
    claim("E: MORAL mean score 0.25 to 0.73 per order", near(by_order.min(), 0.25) and near(by_order.max(), 0.73), (round(by_order.min(), 3), round(by_order.max(), 3)))
    claim("E: GCN mean score 0.04 to 0.59 per order", near(gcn.min(), 0.04, 0.01) and near(gcn.max(), 0.59, 0.01), (round(gcn.min(), 3), round(gcn.max(), 3)))


def moral_claims() -> None:
    by_k = pd.read_csv(RESULTS_DIR / "composition_nf.csv").groupby(["dataset", "seed", "model"], as_index=False)["NF"].mean()
    nf = by_k.groupby(["dataset", "model"])["NF"].mean()
    summary = pd.read_csv(RESULTS_DIR / "composition_summary.csv").groupby(["dataset", "model"])[["AUC", "SP"]].mean()
    higher = [d for d in MAIN_DATASETS if summary.loc[(d, "MORAL"), "AUC"] > summary.loc[(d, "GCN"), "AUC"]]
    claim("6.4: MORAL AUC higher on four graphs", len(higher) == 4 and "facebook" not in higher, higher)
    claim("6.4: MORAL SP larger on all five, same transform", all(summary.loc[(d, "MORAL"), "SP"] > summary.loc[(d, "GCN_rank"), "SP"] for d in MAIN_DATASETS))
    larger = [d for d in ("facebook", "pokec", "citeseer") if nf[(d, "MORAL")] > 1.3 * nf[(d, "GCN_rank")]]
    comparable = [d for d in ("polblogs", "synthetic") if abs(nf[(d, "MORAL")] / nf[(d, "GCN_rank")] - 1) < 0.05]
    claim("6.4: larger on 3 graphs, comparable on 2", len(larger) == 3 and len(comparable) == 2)


def crosshop_claims() -> None:
    pairs = pd.read_csv(RESULTS_DIR / "crosshop_pairs.csv")
    claim("6.2: same sign on 57 of 65", pairs["same_sign"].sum() == 57 and len(pairs) == 65)
    claim("F: targeted larger on 60", pairs["targeted_larger"].sum() == 60)
    clear = pairs[pairs["clear_random"]]
    claim("F: 48 of 51 above sd", clear["same_sign"].sum() == 48 and len(clear) == 51)
    disagreeing = clear[~clear["same_sign"]]
    claim("F: those three are Synthetic, target 3", (disagreeing["dataset"] == "synthetic").all() and (disagreeing["target"] == 3).all())
    ratios = pairs.groupby("dataset")["ratio"].median()
    claim("F: median random/targeted 18-38%", near(ratios.min(), 0.18) and near(ratios.max(), 0.38), ratios.round(2).to_dict())
    level = pairs["significant_level"]
    claim("6.2: 27 of 64 remain on steps", level.sum() == 64 and (level & pairs["significant_step"]).sum() == 27)
    medians = pairs.groupby("dataset").agg(a=("r_level", lambda s: s.abs().median()), b=("r_step", lambda s: s.abs().median()))
    claim("F: median |r| 0.81-0.99 to 0.17-0.50", near(medians["a"].min(), 0.81) and near(medians["a"].max(), 0.99) and near(medians["b"].min(), 0.17) and near(medians["b"].max(), 0.50))
    mismatch = pairs[pairs["significant_level"] & ~pairs["sign_matches_change"]]
    claim("F: sign mismatch only on Polblogs k=6", (mismatch["dataset"] == "polblogs").all() and (mismatch["k"] == 6).all(), len(mismatch))
    def change(dataset, target, k):
        frame = pd.read_csv(RESULTS_DIR / dataset / "rewiring.csv")
        t = frame[(frame["target_k"] == target) & (frame["k"] == k)].sort_values("iteration")["NB"]
        return t.iloc[-1] / t.iloc[0] - 1

    claim("6.2: Polblogs target 2: k=1 falls, k=3 rises, both < 10%", -0.1 < change("polblogs", 2, 1) < 0 < change("polblogs", 2, 3) < 0.1)
    claim("6.2: Facebook target 1 raises k=3 and k=6", change("facebook", 1, 3) > 0 and change("facebook", 1, 6) > 0)
    claim("6.2: Synthetic targets 1, 2 raise k=3", change("synthetic", 1, 3) > 0 and change("synthetic", 2, 3) > 0)
    claim("6.2: more than doubles k=5", change("polblogs", 2, 5) > 1 and change("facebook", 1, 5) > 1 and change("facebook", 2, 5) > 1)
    p = pairs[pairs["dataset"].isin(["citeseer", "pokec"])]
    claim("6.2: Citeseer and Pokec all reduced", (p["targeted"] < 0).all())


def post_claims() -> None:
    base = _load.baselines()
    selected = _load.select_validated(_load.postprocessed(), base, "target")
    rows = []
    for (d, m, target), g in selected.groupby(["dataset", "model", "target_k"]):
        ref = base[(base["dataset"] == d) & (base["model"] == m)].set_index("seed")
        for k in _load.meta(d)["K"]:
            before = ref.loc[g["seed"], f"NF{k}"].to_numpy()
            rows.append({"dataset": d, "model": m, "target": int(target), "k": k, "diff": np.abs(g[f"NF{k}"].to_numpy() - before).max(), "rel": (g[f"NF{k}"].mean() / before.mean() - 1) * 100})
    leak = pd.DataFrame(rows)
    above = leak[leak["k"] > leak["target"]]
    claim("6.3: gaps above the target exactly unchanged", (above["diff"] == 0).all(), above["diff"].max())
    below = leak[leak["k"] < leak["target"]]
    worst = below.groupby("model")["rel"].agg(lambda s: s.abs().max())
    claim("6.3/F: largest leak 15% GCN, 16% N2V, 41% SAGE", near(worst["GCN"], 14.9, 0.1) and near(worst["N2V"], 15.7, 0.3) and near(worst["SAGE"], 41.2, 0.3), worst.round(1).to_dict())
    shift = pd.read_csv(RESULTS_DIR / "distance_shift.csv")
    print(f"    distance_shift columns: {list(shift.columns)[-2:]}")
    share, disconnected = shift.iloc[:, -2].round(0).tolist(), shift.iloc[:, -1].round(1).tolist()
    claim("F: 93, 99, 68, 35, 47% at training distance 2", share == [93, 99, 68, 35, 47], share)
    claim("F: disconnected 1.2, 0.1, 1.2, 35.3, 0%", disconnected == [1.2, 0.1, 1.2, 35.3, 0.0], disconnected)

    held = pd.concat([pd.read_csv(p) for d in MAIN_DATASETS for p in (RESULTS_DIR / d).glob("seed_*/post_heldout/GCN.csv")])
    claim("6.3: full-capacity held-out exactly unchanged", (held["NF_eval_after"] == held["NF_eval_before"]).all() and held["seed"].nunique() == 10)
    g = held.groupby(["dataset", "k"]).mean(numeric_only=True)
    g["closed"] = (1 - g["NF_offset_eval_after"] / g["NF_eval_before"]) * 100
    others = g.drop(index="facebook", level="dataset")
    claim("6.3: offset closes 95-99%, except Facebook 22-76%", others["closed"].min() >= 94.9 and others["closed"].max() <= 99.6 and near(g.loc["facebook", "closed"].min(), 22, 0.6) and near(g.loc["facebook", "closed"].max(), 76, 0.6))
    drop = (g["AUC"] - g["offset_AUC"])
    claim("6.3: offset AUC within 0.04 except Synthetic k=2,3", (drop.drop([("synthetic", 2), ("synthetic", 3)]) < 0.04).all() and (drop.loc[[("synthetic", 2), ("synthetic", 3)]] > 0.04).all())
    baselines = pd.read_csv(RESULTS_DIR / "heldout_baselines.csv").groupby(["dataset", "k", "model"])["NF_eval"].mean().groupby(level=[0, 1]).min()
    claim("6.3: offset below best baseline at 14 of 15", (g["NF_offset_eval_after"] < baselines).sum() == 14 and len(g) == 15)
    claim("F: 3 to 6 scalars, up to 8.5e5 free scores", set(held["n_free_parameters_offset"]) == {3, 6} and near(held["n_free_parameters_full"].max(), 8.5e5, 1e4))


def aggregated_claims() -> None:
    base = _with_aggregates(_load.baselines(), MAIN_DATASETS)
    weighted = _with_aggregates(_load.weighted(), MAIN_DATASETS)
    moral = _moral_frame(MAIN_DATASETS)
    pool = pd.concat([base, moral], ignore_index=True)
    violations = []
    for d in MAIN_DATASETS:
        ours = _processed(weighted, base, d, "GCN").set_index("seed")
        for column in ("NF_mean", "NF_weighted"):
            for name in (*FAIRNESS_BASELINES, "MORAL"):
                other = pool[(pool["dataset"] == d) & (pool["model"] == name)].set_index("seed")[column]
                for seed, value in other.items():
                    if ours.loc[seed, column] >= value:
                        violations.append((d, column, name, seed, ours.loc[seed, column] - value))
    claim("6.4: every seed but one (EDITS, Facebook, 4e-6)", len(violations) == 1 and violations[0][:3] == ("facebook", "NF_weighted", "EDITS") and near(violations[0][4], 4e-6, 1e-6), violations)
    dyadic = _dyadic_frame(MAIN_DATASETS)
    table = {}
    for d in MAIN_DATASETS:
        ref = base[(base["dataset"] == d) & (base["model"] == "GCN")]
        table[d] = (ref[["SP", "NF_mean"]].mean(), _processed(dyadic, base, d, "GCN", method="dyadic")[["SP", "NF_mean"]].mean(), _processed(weighted, base, d, "GCN")[["SP", "NF_mean"]].mean())
    claim("6.4: correcting NF~ lowers SP on all five", all(t[2]["SP"] < t[0]["SP"] for t in table.values()))
    claim("6.4: SP correction raises gaps on Polblogs, Facebook", table["polblogs"][1]["NF_mean"] > table["polblogs"][0]["NF_mean"] and table["facebook"][1]["NF_mean"] > table["facebook"][0]["NF_mean"])
    claim("6.4: about a sixth on Citeseer, Synthetic", all(0.12 < 1 - table[d][1]["NF_mean"] / table[d][0]["NF_mean"] < 0.2 for d in ("citeseer", "synthetic")))

    scale = pd.read_csv(RESULTS_DIR / "scale_postprocessed.csv").groupby(["dataset", "seed", "model"], as_index=False)[["NF_sf", "NF_comp", "mean_score"]].mean()
    others = pd.read_csv(RESULTS_DIR / "composition_nf.csv")
    others = others[others["model"].isin([*FAIRNESS_BASELINES, "MORAL"])].groupby(["dataset", "seed", "model"], as_index=False)["NF_sf"].mean()
    for d in MAIN_DATASETS:
        ours = scale[(scale["dataset"] == d) & (scale["model"] == "GCN-NF")].set_index("seed")["NF_sf"]
        pool_d = others[others["dataset"] == d]
        best = pool_d.groupby("model")["NF_sf"].mean().idxmin()
        theirs = pool_d[pool_d["model"] == best].set_index("seed")["NF_sf"]
        p = wilcoxon_p(ours, theirs.loc[ours.index])
        claim(f"6.4/F: lowest scale-free gap on {d}, p<0.01", ours.mean() < pool_d.groupby("model")["NF_sf"].mean().min() and p < 0.01, (best, round(p, 4)))
    means = scale.groupby(["dataset", "model"])[["NF_sf", "mean_score"]].mean()
    by_order = pd.read_csv(RESULTS_DIR / "scale_postprocessed.csv").groupby(["dataset", "model", "k"], as_index=False)["NF_sf"].mean()
    structural = pd.read_csv(RESULTS_DIR / "composition_nf.csv")
    structural = structural[structural["model"] == "GCN"].groupby(["dataset", "k"], as_index=False)["NB"].mean()
    by_order = by_order.merge(structural, on=["dataset", "k"])
    below = {m: int((g["NF_sf"] < g["NB"]).sum()) for m, g in by_order.groupby("model")}
    claim("6.4: scale-free gap below NB at 14 of 21 orders, against 3", len(by_order) == 63 and below == {"GCN": 3, "GCN-NF": 14, "GCN-SP": 3}, below)
    claim("6.4: Synthetic mean score 0.27 to 0.14", near(means.loc[("synthetic", "GCN"), "mean_score"], 0.27) and near(means.loc[("synthetic", "GCN-NF"), "mean_score"], 0.14))

    grid = weighted[weighted["model"] == "GCN"].groupby(["dataset", "alpha"], as_index=False)[["AUC", "Hits50", "NF_weighted"]].mean()
    pool_means = pool.groupby(["dataset", "model"])[["AUC", "Hits50", "NF_weighted"]].mean()
    for utility, wins_expected, feasible_expected in (("AUC", 22, 26), ("Hits50", 20, 27)):
        wins = feasible = 0
        for d in MAIN_DATASETS:
            for name in (*FAIRNESS_BASELINES, "MORAL"):
                row = pool_means.loc[(d, name)]
                reachable = grid[(grid["dataset"] == d) & (grid[utility] >= row[utility])]
                if len(reachable):
                    feasible += 1
                    wins += reachable["NF_weighted"].min() < row["NF_weighted"]
        claim(f"F: equal {utility}: {wins_expected} of {feasible_expected}", wins == wins_expected and feasible == feasible_expected, (wins, feasible))

    citeseer_before = base[(base["dataset"] == "citeseer") & (base["model"] == "GCN")][["EO", "Hits50"]].mean()
    citeseer_after = _processed(weighted, base, "citeseer", "GCN")[["EO", "Hits50"]].mean()
    claim("6.4: Citeseer EO 0.042 to 0.244, Hits@50 0.40 to 0.19", near(citeseer_before["EO"], 0.042, 0.001) and near(citeseer_after["EO"], 0.244, 0.001) and near(citeseer_before["Hits50"], 0.40) and near(citeseer_after["Hits50"], 0.19, 0.006))
    polblogs_before = base[(base["dataset"] == "polblogs") & (base["model"] == "GCN")][["EO", "Hits50"]].mean()
    polblogs_after = _processed(weighted, base, "polblogs", "GCN")[["EO", "Hits50"]].mean()
    claim("6.4: Polblogs EO 0.293 to 0.079", near(polblogs_before["EO"], 0.293, 0.001) and near(polblogs_after["EO"], 0.079, 0.001))
    robust = pd.read_csv(RESULTS_DIR / "alpha_criterion_robustness.csv").set_index(["dataset", "weight"])
    claim("E: Synthetic at weight 3", near(robust.loc[("synthetic", 2.0), "AUC"], 0.551, 0.001) and near(robust.loc[("synthetic", 3.0), "AUC"], 0.650, 0.001) and near(robust.loc[("synthetic", 2.0), "NF_weighted"], 0.021, 0.001) and near(robust.loc[("synthetic", 3.0), "NF_weighted"], 0.081, 0.001))
    stable = all(abs(robust.loc[(d, w), "AUC"] - robust.loc[(d, 2.0), "AUC"]) < 0.0005 for d in ("polblogs", "facebook", "citeseer") for w in (1.0, 3.0))
    claim("E: unchanged on Polblogs, Facebook, Citeseer", stable)
    group = pd.read_csv(RESULTS_DIR / "auc_by_group.csv").groupby(["dataset", "group", "model"])["AUC"].mean()
    delta = group.xs("GCN-NF", level="model") - group.xs("GCN", level="model")
    claim("Impact: Pokec, smaller group -0.053, other +0.003", near(delta[("pokec", 0)], -0.053, 0.001) and near(delta[("pokec", 1)], 0.003, 0.001), delta.loc["pokec"].round(3).to_dict())


def pareto_claims() -> None:
    base = _with_aggregates(_load.baselines(datasets=MAIN_DATASETS), MAIN_DATASETS)
    moral = _moral_frame(MAIN_DATASETS)
    curves, ours, raws = {}, {}, {}
    for d in MAIN_DATASETS:
        subset = base[base["dataset"] == d]
        raws[d] = subset[subset["model"] == "GCN"]
        ours[d] = swept(d, "GCN-NF", raws[d])
        rows = [swept(d, m, subset[subset["model"] == m]).assign(method=m) for m in SWEPT]
        rows.append(point_means(d, subset, moral).rename_axis("method").reset_index())
        curves[d] = pd.concat(rows, ignore_index=True)
    claim("F: frontier of GCN-NF over 20 values of alpha", all(ours[d]["value"].nunique() == 20 for d in MAIN_DATASETS))

    def lowest(d: str, gap: str) -> pd.Series:
        return ours[d].sort_values([gap, "AUC"], ascending=[True, False]).iloc[0]

    def below(d: str, gap: str) -> pd.DataFrame:
        return curves[d][curves[d][gap] < lowest(d, gap)[gap]]

    claim("F: no baseline below GCN-NF on NF~", all(below(d, "NF_weighted").empty for d in MAIN_DATASETS))
    undominated = []
    for d in MAIN_DATASETS:
        keep = frontier(ours[d]["NF_weighted"].to_numpy(), ours[d]["AUC"].to_numpy())
        xs, ys = ours[d]["NF_weighted"].to_numpy()[keep], ours[d]["AUC"].to_numpy()[keep]
        for method, group in curves[d].groupby("method"):
            own = group.iloc[frontier(group["NF_weighted"].to_numpy(), group["AUC"].to_numpy())]
            for _, row in own.iterrows():
                if row["AUC"] < raws[d]["AUC"].mean() and not np.any((xs <= row["NF_weighted"]) & (ys >= row["AUC"])):
                    undominated.append((d, method, row["AUC"]))
    pairs = {(d, method) for d, method, _ in undominated}
    claim("F: undominated on NF~ at a lower AUC than GCN", pairs == {("synthetic", "CrossWalk"), ("synthetic", "FairWalk"), ("citeseer", "Graphair"), ("pokec", "UGE")}, sorted(pairs))
    claim("F: UGE within 0.001 of GCN on Pokec", all(raws["pokec"]["AUC"].mean() - auc < 0.001 for d, _, auc in undominated if d == "pokec"))

    lower_sp = {d for d in MAIN_DATASETS if len(below(d, "SP"))}
    claim("F: lower SP on Polblogs, Facebook and Pokec", lower_sp == {"polblogs", "facebook", "pokec"}, sorted(lower_sp))
    claim("F: lower SP at a lower AUC", all((below(d, "SP")["AUC"] < lowest(d, "SP")["AUC"]).all() for d in lower_sp))
    crosswalk = curves["polblogs"][curves["polblogs"]["method"] == "CrossWalk"].sort_values("SP").iloc[0]
    point = lowest("polblogs", "SP")
    claim("F: Polblogs, CrossWalk SP 0.06 at 0.64, against 0.17 at 0.87", near(crosswalk["SP"], 0.06) and near(crosswalk["AUC"], 0.64) and near(point["SP"], 0.17) and near(point["AUC"], 0.87))

    claim("F: lower EO on every graph", all(len(below(d, "EO")) for d in MAIN_DATASETS))

    def eo_point(d: str, method: str) -> pd.Series:
        return below(d, "EO")[below(d, "EO")["method"] == method].sort_values("EO").iloc[0]

    uge, point = eo_point("polblogs", "UGE"), lowest("polblogs", "EO")
    claim("F: UGE on Polblogs, EO 0.015 against 0.045, AUC within 0.003", near(uge["EO"], 0.015, 0.001) and near(point["EO"], 0.045, 0.001) and abs(uge["AUC"] - point["AUC"]) < 0.003, (uge["EO"], point["EO"], uge["AUC"], point["AUC"]))
    moral_point, point = eo_point("facebook", "MORAL"), lowest("facebook", "EO")
    rank_scale = pd.read_csv(RESULTS_DIR / "composition_summary.csv").groupby(["dataset", "model"])["EO"].mean()[("facebook", "GCN_rank")]
    claim("F: MORAL on Facebook, EO 0.002 against 0.005 on the rank scale, AUC within 0.003", near(moral_point["EO"], 0.002, 0.001) and near(rank_scale, 0.005, 0.001) and moral_point["EO"] < rank_scale and abs(moral_point["AUC"] - point["AUC"]) < 0.003, (moral_point["EO"], rank_scale, moral_point["AUC"], point["AUC"]))
    point = lowest("citeseer", "EO")
    claim("F: UGE and CrossWalk on Citeseer, lower EO at a higher AUC", all((below("citeseer", "EO").query("method == @m")["AUC"] > point["AUC"]).any() for m in ("UGE", "CrossWalk")))
    claim("F: lower EO on Pokec and Synthetic lowers AUC by more than 0.05", all((lowest(d, "EO")["AUC"] - below(d, "EO")["AUC"]).min() > 0.05 for d in ("pokec", "synthetic")))

    grid = ours["facebook"].dropna(subset=["value"])
    facebook = raws["facebook"][["AUC", "EO"]].mean()
    claim("F: on Facebook no alpha improves EO or AUC over GCN", (grid["EO"] >= facebook["EO"] - 1e-9).all() and (grid["AUC"] <= facebook["AUC"] + 1e-9).all())
    keep = frontier(ours["citeseer"]["EO"].to_numpy(), ours["citeseer"]["AUC"].to_numpy())
    claim("F: on Citeseer only the largest alpha stay on the EO frontier", ours["citeseer"]["value"].iloc[keep].min() >= 0.003, ours["citeseer"]["value"].iloc[keep].tolist())

    gaps = {d: 0.0 for d in MAIN_DATASETS}
    weighted = _load.weighted(datasets=MAIN_DATASETS)
    weighted = weighted[weighted["model"] == "GCN"]
    for d in MAIN_DATASETS:
        refit = pd.read_csv(RESULTS_DIR / "frontiers" / d / "GCN-NF.csv").rename(columns={"value": "alpha"})
        stored = weighted[weighted["dataset"] == d]
        joined = [abs(a - r) for alpha in stored["alpha"].unique() for s in stored["seed"].unique()
                  for a, r in zip(stored[np.isclose(stored["alpha"], alpha) & (stored["seed"] == s)]["AUC"], refit[np.isclose(refit["alpha"], alpha) & (refit["seed"] == s)]["AUC"])]
        assert len(joined) == 50
        gaps[d] = max(joined)
    claim("F.5: refit AUC within 0.005, 0.035 on Synthetic", all(v <= 0.005 for d, v in gaps.items() if d != "synthetic") and gaps["synthetic"] <= 0.035, {d: round(v, 4) for d, v in gaps.items()})


def sensitivity_claims() -> None:
    selection = pd.read_csv(RESULTS_DIR / "min_size_target_hops.csv")
    chosen = {(r["dataset"], r["min_size"]): r["target_hops"] for _, r in selection.iterrows()}
    claim("F: Polblogs {2,4,5} at 5 and 10", chosen[("polblogs", 5)] == "2 4 5" and chosen[("polblogs", 10)] == "2 4 5")
    claim("F: Facebook {2,4,6} at 5, {2,4,5} at 10", chosen[("facebook", 5)] == "2 4 6" and chosen[("facebook", 10)] == "2 4 5")
    claim("F: others unchanged", all(chosen[(d, m)] == "2 3 4" for d in ("pokec", "citeseer", "synthetic") for m in (5, 10)))
    weighted = pd.read_csv(RESULTS_DIR / "min_size_weighted.csv")
    claim("F: GCN-NF~ lowest under restricted weights", (weighted["GCN_NF"] <= weighted["best_baseline_NF"]).all(), weighted[weighted["GCN_NF"] > weighted["best_baseline_NF"]].to_dict("records"))
    frame = pd.read_csv(RESULTS_DIR / "min_size_sensitivity.csv").set_index(["dataset", "k"])
    claim("F: Polblogs k=5, 6 rises", near(frame.loc[("polblogs", 5), "NB_1"], 0.166, 0.001) and near(frame.loc[("polblogs", 5), "NB_10"], 0.419, 0.001) and near(frame.loc[("polblogs", 6), "NB_5"], 0.295, 0.001))
    claim("F: Facebook k=6 falls", near(frame.loc[("facebook", 6), "NB_1"], 0.060, 0.001) and near(frame.loc[("facebook", 6), "NB_10"], 0.009, 0.001))
    citeseer = frame.loc["citeseer"]
    claim("F: Citeseer falls by up to 20%", near((1 - citeseer["NB_10"] / citeseer["NB_1"]).max(), 0.20, 0.006))


def segregation_claims() -> None:
    frame = pd.read_csv(RESULTS_DIR / "segregation_endpoints.csv")
    freed = frame.pivot_table(index=["dataset", "model", "seed"], columns="strategy", values="freed")
    means = freed.groupby(level=[0, 1]).mean()
    hits = frame.pivot_table(index=["dataset", "model"], columns="strategy", values="hits")
    cases = [(d, m) for d in SEGREGATION for m in ("GCN", "SAGE")]

    def p(dataset, model, a, b):
        g = freed.loc[(dataset, model)]
        return wilcoxon_p(g[a], g[b])

    claim("6.5: greedy above dyadic in all 8", all(means.loc[c, "khop"] > means.loc[c, "dyadic"] for c in cases))
    structure_more = [c for c in cases if means.loc[c, "dyadic_segregated"] > means.loc[c, "khop"]]
    claim("F.4: structure-aware above the greedy on Polblogs, Pokec/GCN, Facebook/GCN", set(structure_more) == {("polblogs", "GCN"), ("polblogs", "SAGE"), ("pokec", "GCN"), ("facebook", "GCN")}, structure_more)
    claim("F.4: comparable on Facebook", abs(means.loc[("facebook", "GCN"), "dyadic_segregated"] - means.loc[("facebook", "GCN"), "khop"]) < 3 and abs(means.loc[("facebook", "SAGE"), "dyadic_segregated"] - means.loc[("facebook", "SAGE"), "khop"]) < 3)
    low_more = [c for c in cases if means.loc[c, "low_degree"] > means.loc[c, "khop"]]
    claim("6.5: inter-group greedy above structure-aware in 5", sum(means.loc[c, "khop_inter"] > means.loc[c, "dyadic_segregated"] for c in cases) == 5)
    claim("F.4: random most nodes on 3 of 4", all(means.loc[(d, m), "random_inter"] == means.loc[(d, m)].max() for d in ("polblogs", "pokec", "citeseer") for m in ("GCN", "SAGE")) and all(means.loc[("facebook", m), "random_inter"] < means.loc[("facebook", m)].max() for m in ("GCN", "SAGE")))
    claim("F.4: random 98, 12, 93, 125", [round(means.loc[(d, "GCN"), "random_inter"]) for d in SEGREGATION] == [98, 12, 93, 125])
    claim("F.4: structure-aware 47, 16, 65, 33 with GCN, 33, 12, 38, 34 with SAGE", [round(means.loc[(d, "GCN"), "dyadic_segregated"]) for d in SEGREGATION] == [47, 16, 65, 33] and [round(means.loc[(d, "SAGE"), "dyadic_segregated"]) for d in SEGREGATION] == [33, 12, 38, 34])
    claim("6.5: random almost no held-out edge", hits["random_inter"].max() <= 1.0, hits["random_inter"].max())
    claim("6.5: greedy significantly above SP post in all 8", all(p(*c, "khop", "sp_post") < 0.01 and means.loc[c, "khop"] > means.loc[c, "sp_post"] for c in cases))
    claim("6.5: greedy significantly above NF post in 7", sum(p(*c, "khop", "nf_post") < 0.05 and means.loc[c, "khop"] > means.loc[c, "nf_post"] for c in cases) == 7)
    claim("6.5: NF post not significantly above SP post", all(p(*c, "nf_post", "sp_post") > 0.05 for c in cases), {c: round(p(*c, "nf_post", "sp_post"), 3) for c in cases})
    claim("6.5: NF post close to or below dyadic except Pokec/GCN", all(means.loc[c, "nf_post"] <= means.loc[c, "dyadic"] + 0.6 for c in cases if c != ("pokec", "GCN")) and means.loc[("pokec", "GCN"), "nf_post"] > means.loc[("pokec", "GCN"), "dyadic"] + 5)



def rank_correlation_claim() -> None:
    base = _load.baselines()
    wrong = []
    for d in MAIN_DATASETS:
        info = _load.meta(d)
        nb = {int(k): v for k, v in info["NB"].items()}
        for model in ("N2V", "GCN", "SAGE"):
            row = base[(base["dataset"] == d) & (base["model"] == model)].mean(numeric_only=True)
            ks = sorted(nb)
            rho = spearmanr([nb[k] for k in ks], [row[f"NF{k}"] for k in ks])[0]
            if not rho > 0:
                wrong.append((d, model, round(rho, 2)))
    claim("6.1: profiles positively rank-correlated", not wrong, wrong)


def budget_claims() -> None:
    path = RESULTS_DIR / "recommendation_budget.csv"
    if not path.exists():
        print("[SKIP] budget claims: results not available")
        return
    frame = pd.read_csv(path)
    frame = frame[frame["budget"] == 10]
    claim("budget: 10 seeds on all five graphs", (frame.groupby("dataset")["seed"].nunique() == 10).all())
    means = frame.groupby(["dataset", "model"])[["NF_rank", "reach"]].mean()
    reach_raw = {d: means.loc[(d, "GCN"), "reach"] for d in MAIN_DATASETS}
    reach_nf = {d: means.loc[(d, "GCN-NF"), "reach"] for d in MAIN_DATASETS}
    reach_sp = {d: means.loc[(d, "GCN-SP"), "reach"] for d in MAIN_DATASETS}
    claim("budget: reach above GCN on all five", all(reach_nf[d] > reach_raw[d] for d in MAIN_DATASETS), {d: round(reach_nf[d], 2) for d in MAIN_DATASETS})
    lower = [d for d in MAIN_DATASETS if means.loc[(d, "GCN-NF"), "NF_rank"] < means.loc[(d, "GCN"), "NF_rank"]]
    claim("budget: rank gap lower on four, higher on Facebook", len(lower) == 4 and "facebook" not in lower, lower)
    order = ["polblogs", "facebook", "pokec", "citeseer", "synthetic"]
    claim("6.5: reach 92, 61, 75, 77, 99%", [round(reach_nf[d] * 100) for d in order] == [92, 61, 75, 77, 99], [round(reach_nf[d] * 100, 1) for d in order])
    claim("6.5: before correction 36, 58, 28, 58, 0.2%", [round(reach_raw[d] * 100, 1 if d == "synthetic" else 0) for d in order] == [36, 58, 28, 58, 0.2], [round(reach_raw[d] * 100, 1) for d in order])
    claim("F: rank gap 0.45-0.39, 0.37-0.10, 0.03-0.11", near(means.loc[("polblogs", "GCN"), "NF_rank"], 0.45) and near(means.loc[("polblogs", "GCN-NF"), "NF_rank"], 0.39) and near(means.loc[("pokec", "GCN"), "NF_rank"], 0.37) and near(means.loc[("pokec", "GCN-NF"), "NF_rank"], 0.09) and near(means.loc[("facebook", "GCN"), "NF_rank"], 0.03) and near(means.loc[("facebook", "GCN-NF"), "NF_rank"], 0.11))
    everything = pd.read_csv(path)
    reach = everything.pivot_table(index=["dataset", "seed", "budget"], columns="model", values="reach")
    for budget, expected in ((5, 4), (10, 5), (20, 3)):
        at_budget = reach.xs(budget, level="budget")
        wins = sum(at_budget.loc[d, "GCN-NF"].mean() > at_budget.loc[d, "GCN-SP"].mean() and wilcoxon_p(at_budget.loc[d, "GCN-NF"], at_budget.loc[d, "GCN-SP"]) < 0.05 for d in order)
        claim(f"6.5/F: reach significantly above SP on {expected} graphs at B={budget}", wins == expected, wins)
        claim(f"F: reach above GCN on all five at B={budget}", all(at_budget.loc[d, "GCN-NF"].mean() > at_budget.loc[d, "GCN"].mean() for d in order))
    claim("6.5: significant on Facebook at B=10", wilcoxon_p(reach.xs(10, level="budget").loc["facebook", "GCN-NF"], reach.xs(10, level="budget").loc["facebook", "GCN-SP"]) < 0.05)
    below_random = [d for d in order if means.loc[(d, "GCN-NF"), "NF_rank"] < means.loc[(d, "random"), "NF_rank"]]
    claim("F: below random list on Pokec and Citeseer, above on Polblogs and Facebook", {"pokec", "citeseer"} <= set(below_random) and not {"polblogs", "facebook"} & set(below_random), below_random)
    overall = frame.groupby(["dataset", "model"])["rec_gap"].mean()
    lower_sp = {d for d in order if overall[(d, "GCN-SP")] < overall[(d, "GCN-NF")]}
    claim("F: overall gap of GCN-SP lower on Polblogs, Facebook, Pokec, Citeseer", lower_sp == {"polblogs", "facebook", "pokec", "citeseer"}, lower_sp)
    scarce_budget_claims(everything, order)


def scarce_budget_claims(everything: pd.DataFrame, order: list[str]) -> None:
    """Section 6.5 at every budget, for GCN and SAGE."""
    budgets = sorted(everything["budget"].unique())
    means = everything.groupby(["dataset", "budget", "model"])["reach"].mean().to_frame()
    reach = everything.pivot_table(index=["dataset", "budget", "seed"], columns="model", values="reach")
    claim("6.5: budgets 1 to 50", budgets == [1, 2, 5, 10, 20, 50], budgets)
    claim("6.5: SAGE-NF above SAGE on all five at B=10 and up to B=20", all(means.loc[(d, b, "SAGE-NF"), "reach"] > means.loc[(d, b, "SAGE"), "reach"] for d in order for b in (1, 2, 5, 10, 20)))
    claim("6.5: GCN-SP also above GCN up to B=20, except on Facebook at B=10", all(means.loc[(d, b, "GCN-SP"), "reach"] > means.loc[(d, b, "GCN"), "reach"] for d in order for b in (1, 2, 5, 10, 20) if (d, b) != ("facebook", 10)))
    claim("6.5: GCN-SP not above GCN on Facebook at B=10", abs(means.loc[("facebook", 10, "GCN-SP"), "reach"] - means.loc[("facebook", 10, "GCN"), "reach"]) < 0.001)
    claim("F: GCN-NF above GCN up to B=20", all(means.loc[(d, b, "GCN-NF"), "reach"] > means.loc[(d, b, "GCN"), "reach"] for d in order for b in (1, 2, 5, 10, 20)))
    at_10 = reach.xs(10, level="budget")
    claim("6.5: SAGE-SP significantly above SAGE-NF on Pokec", means.loc[("pokec", 10, "SAGE-SP"), "reach"] > means.loc[("pokec", 10, "SAGE-NF"), "reach"] and wilcoxon_p(at_10.loc["pokec", "SAGE-SP"], at_10.loc["pokec", "SAGE-NF"]) < 0.05)
    claim("6.5: SAGE-SP as many on Synthetic", wilcoxon_p(at_10.loc["synthetic", "SAGE-SP"], at_10.loc["synthetic", "SAGE-NF"]) > 0.05)
    catch_up = {d: next((b for b in budgets if means.loc[(d, b, "random"), "reach"] >= means.loc[(d, b, "GCN-NF"), "reach"]), None) for d in order}
    claim("F: random lists catch up from 5 on Polblogs to 20 on Citeseer", catch_up == {"polblogs": 5, "facebook": 1, "pokec": 10, "citeseer": 20, "synthetic": 10}, catch_up)


def candidate_claims() -> None:
    """Pair support of the stored scores, costs, and utility over candidate pairs."""
    worst, files, share = 1.0, 0, {}
    for d in MAIN_DATASETS:
        with open(RESULTS_DIR / d / "khop_full.pkl", "rb") as fh:
            matrices = pickle.load(fh)
        matrices = matrices.get("matrices", matrices)
        with open(RESULTS_DIR / d / "target_k.json") as fh:
            ks = json.load(fh)["K"]
        reported = sum((sp.csr_matrix(matrices[k]) != 0).astype(np.int8) for k in ks).tocsr()
        for path in sorted(RESULTS_DIR.glob(f"{d}/seed_*/scores/*.npz")):
            stored = sp.load_npz(path).tocsr()
            stored.data = np.ones_like(stored.data)
            worst = min(worst, reported.multiply(stored).nnz / reported.nnz)
            files += 1
        n = reported.shape[0]
        share[d] = sp.load_npz(RESULTS_DIR / d / "seed_0" / "scores" / "GCN.npz").nnz / (n * (n - 1))
    claim("5.2: stored scores cover every pair at every reported distance", files == 550 and worst == 1.0, (files, worst))
    claim("E/F.4: support is nearly every pair on four graphs, a fifth on Citeseer", near(share["citeseer"], 0.20, 0.01) and all(v > 0.999 for d, v in share.items() if d != "citeseer"), {d: round(v, 4) for d, v in share.items()})

    base = _with_aggregates(_load.baselines(), MAIN_DATASETS)
    weighted = _with_aggregates(_load.weighted(), MAIN_DATASETS)
    loss = {d: base[(base["dataset"] == d) & (base["model"] == "GCN")]["AUC"].mean() - _processed(weighted, base, d, "GCN")["AUC"].mean() for d in MAIN_DATASETS}
    claim("7: AUC cost negligible on Facebook and Pokec, large on Citeseer and Synthetic", all(loss[d] < 0.005 for d in ("facebook", "pokec")) and all(loss[d] > 0.05 for d in ("citeseer", "synthetic")), {d: round(v, 3) for d, v in loss.items()})

    budget = pd.read_csv(RESULTS_DIR / "recommendation_budget.csv")
    precision = budget.groupby(["dataset", "budget", "model"])["precision"].mean().unstack("model")
    claim("F.5: lists hold fewer held-out edges after post-processing, every graph and budget", all((precision[f"{m}-{p}"] < precision[m]).all() for m in ("GCN", "SAGE") for p in ("NF", "SP")))
    at_10 = precision.xs(10, level="budget")
    claim("F.5: at the level of random lists, or below, on Citeseer and Synthetic at B=10", all(at_10.loc[d, f"{m}-NF"] < 1.1 * at_10.loc[d, "random"] for d in ("citeseer", "synthetic") for m in ("GCN", "SAGE")))
    hits = pd.read_csv(RESULTS_DIR / "segregation_endpoints.csv").pivot_table(index=["dataset", "model"], columns="strategy", values="hits")
    claim("F.5: fewer held-out edges in the global top 100 after post-processing", all(hits.loc[(d, m), s] < hits.loc[(d, m), "top"] for d in SEGREGATION for m in ("GCN", "SAGE") for s in ("nf_post", "sp_post")))
    claim("F.5: GCN top 100, 45.0, 74.6, 12.0, 7.3 against 13.7, 52.5, 2.5, 0.0", [round(hits.loc[(d, "GCN"), "top"], 1) for d in SEGREGATION] == [45.0, 74.6, 12.0, 7.3] and [round(hits.loc[(d, "GCN"), "nf_post"], 1) for d in SEGREGATION] == [13.7, 52.5, 2.5, 0.0], [round(hits.loc[(d, "GCN"), s], 2) for s in ("top", "nf_post") for d in SEGREGATION])


def main() -> None:
    for group in (composition_claims, moral_claims, crosshop_claims, post_claims, aggregated_claims, pareto_claims, sensitivity_claims, segregation_claims, rank_correlation_claim, budget_claims, candidate_claims):
        print(f"--- {group.__name__}")
        group()
    print(f"\n{failures} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
