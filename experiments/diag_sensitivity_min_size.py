"""Sensitivity of NB^(k) and NF^(k) to small k-hop neighbourhoods (Appendix F).

Restricts the node averages to nodes with at least ``m`` k-hop neighbours, at
every order k >= 2. Reports the target hops this would select, bootstrap
intervals over nodes at the target hops, and whether GCN-NF~ keeps the lowest
NF~ once the reporting weights use the restricted NB^(k).

Outputs ``results/min_size_sensitivity.csv``, ``results/min_size_target_hops.csv``
and ``results/min_size_weighted.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures"))

import _load  # noqa: E402
from _common import RESULTS_DIR, datasets, full_graph_structure, load_scores, target_hops  # noqa: E402

from khopfair import metrics  # noqa: E402
from khopfair.config import FAIRNESS_BASELINES, MAIN_DATASETS, SEEDS, mitigation_orders  # noqa: E402

MIN_SIZES = (1, 5, 10)
N_BOOTSTRAP = 200
BOOTSTRAP_SEED = 0


def gap(A: sp.csr_matrix, sensitive, groups, scores=None, min_size: int = 1, sample=None) -> float:
    keep = np.asarray((A > 0).sum(axis=1)).ravel() >= min_size
    restricted = A.multiply(keep[:, None]).tocsr()
    weights = sp.csr_matrix(scores) if scores is not None else None
    if sample is not None:
        restricted = restricted[sample][:, sample]
        sensitive = sensitive[sample]
        weights = weights[sample][:, sample] if weights is not None else None
    return metrics.fairness_gap(metrics.group_exposure(restricted, sensitive, weights, groups))


def main() -> None:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows, selection, weighted_rows = [], [], []
    base = _load.baselines()
    for dataset in MAIN_DATASETS:
        meta = target_hops(dataset)
        orders = mitigation_orders(meta["K"])
        G = datasets.load(dataset)
        _, matrices = full_graph_structure(dataset, G)
        sensitive = datasets.sensitive_vector(G)
        groups = sorted(set(sensitive.tolist()))
        scores = [load_scores(dataset, seed, "GCN").tocsr() for seed in SEEDS]
        restricted_nb = {m: {} for m in MIN_SIZES}
        for k in orders:
            A = sp.csr_matrix(matrices[k])
            row = {"dataset": dataset, "k": k, "target": k in meta["target_k"]}
            for m in MIN_SIZES:
                row[f"NB_{m}"] = gap(A, sensitive, groups, None, m)
                row[f"NF_{m}"] = float(np.mean([gap(A, sensitive, groups, s, m) for s in scores]))
                restricted_nb[m][k] = row[f"NB_{m}"]
            if k in meta["target_k"]:
                nb_draws, nf_draws = [], []
                for _ in range(N_BOOTSTRAP):
                    sample = rng.integers(0, A.shape[0], size=A.shape[0])
                    nb_draws.append(gap(A, sensitive, groups, None, 1, sample))
                    nf_draws.append(gap(A, sensitive, groups, scores[0], 1, sample))
                row.update(
                    NB_low=np.percentile(nb_draws, 2.5), NB_high=np.percentile(nb_draws, 97.5),
                    NF_low=np.percentile(nf_draws, 2.5), NF_high=np.percentile(nf_draws, 97.5),
                )
            rows.append(row)
        for m in MIN_SIZES:
            chosen = sorted(sorted(restricted_nb[m], key=restricted_nb[m].get, reverse=True)[:3])
            selection.append({"dataset": dataset, "min_size": m, "target_hops": " ".join(map(str, chosen))})

        reference = base[base["dataset"] == dataset]
        weighted = _load.select_validated(_load.weighted(datasets=[dataset]), reference, "aggregated", "AUC")
        ours = weighted[weighted["model"] == "GCN"]
        for m in MIN_SIZES:
            def score(frame):
                return float(np.mean([restricted_nb[m][k] * frame[f"NF{k}"].mean() for k in orders]))

            best = min(
                (score(reference[reference["model"] == name]), name)
                for name in FAIRNESS_BASELINES
            )
            weighted_rows.append(
                {"dataset": dataset, "min_size": m, "GCN_NF": score(ours), "best_baseline": best[1], "best_baseline_NF": best[0]}
            )
        print(dataset, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "min_size_sensitivity.csv", index=False)
    pd.DataFrame(selection).to_csv(RESULTS_DIR / "min_size_target_hops.csv", index=False)
    pd.DataFrame(weighted_rows).to_csv(RESULTS_DIR / "min_size_weighted.csv", index=False)


if __name__ == "__main__":
    main()
