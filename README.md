# Beyond Dyadic Fairness: Distance-Aware Bias in Graph Link Prediction

Code to reproduce every experiment, figure and table of the paper.

The paper introduces **k-hop fairness**, which conditions the fairness
assessment of link prediction on the graph distance between nodes. It comes
with a predictive gap `NF^(k)`, a structural bias `NB^(k)`, and a
model-agnostic post-processing that mitigates `NF^(k)` at one distance or at
all of them at once (`NF~`).

## Layout

```
khopfair/        the library
  config.py        every protocol constant: seeds, splits, alpha grid, target hops...
  datasets.py      dataset loaders and toy graphs
  splits.py        80/20 edge splits and negative sampling, shared by all methods
  khop.py          k-hop indicator matrices: exact (sparse) and differentiable (Eq. 1)
  metrics.py       NF^(k), NB^(k), SP, EO, AUC, Hits@K
  predictors.py    N2V, GCN, SAGE and the shared logistic head
  baselines.py     FairWalk, CrossWalk, DeBayes, UGE, EDITS, FairMILE, Graphair
  mitigation.py    post-processing (per distance, aggregated, SP) and rewiring
  evaluation.py    all reported metrics in one call
experiments/     one script per experiment; results go to results/
figures/         one script per figure, plus tables.py; outputs go to figures/out/
data/            the six graphs used in the paper
vendor/          the authors' reference code of DeBayes, EDITS, FairMILE and Graphair
reproduce.sh     runs everything, in order
```

## Installation

Python 3.10 and a CUDA 12.1 GPU; the results of the paper were obtained on a
single NVIDIA V100 (32 GB).

```bash
conda create -n khopfair python=3.10
conda activate khopfair
pip install -r requirements.txt
# random-walk binary used by FairMILE
make -C vendor/FairMILE/base_embed_methods/FairWalk/fast-random-walk
```

Keep NumPy at 1.26: torch 2.2 is compiled against NumPy 1.x.

## Reproducing the paper

```bash
bash reproduce.sh                 # all experiments, 10 seeds, then all figures and tables
SEEDS="0" bash reproduce.sh       # a single seed, for a quicker check
```

Every script skips the outputs that already exist, so an interrupted run can be
resumed by launching it again (add `--overwrite` to a script to recompute).
Each step can also be run on its own. The seeds are independent, so they can be
spread over several machines, e.g.
`python experiments/run_models.py --seeds 3`.

What each step computes:

| Script | Paper |
|---|---|
| `experiments/run_structure.py` | orders K, `NB^(k)` and target hops (Table 1, Section 6.1) |
| `experiments/run_rewiring.py` | greedy edge additions against `NB^(k)` (Section 6.2) |
| `experiments/run_toy.py` | toy graphs vs. assortativity (Appendix B, Table 3) |
| `experiments/run_models.py` | 3 link predictors and 7 fairness-aware baselines, scored and evaluated |
| `experiments/run_validation.py` | choice of alpha on a validation split, for the three post-processings |
| `experiments/run_postprocess.py` | post-processing at each target hop (Section 6.3) |
| `experiments/run_weighted.py` | aggregated post-processing on `NF~` (Section 6.4) |
| `experiments/run_dyadic_post.py` | SP post-processing baseline (Section 6.4) |
| `experiments/run_segregation.py` | segregated nodes under recommendations (Section 6.5) |
| `experiments/run_scalability.py` | runtimes, including Deezer (Section 6.6) |

The slowest parts are DeBayes, which runs on CPU and scales poorly with the
number of nodes, and the scalability study on Deezer, which needs about 40 GB
of RAM.

## Figures and tables

`reproduce.sh` ends by writing them to `figures/out/` (PDF and PNG for figures,
LaTeX fragments for tables).

| Paper | Output file | Script |
|---|---|---|
| Figure 2 | `fig2_main` | `fig2_bias_vs_fairness.py` (options in `reproduce.sh`) |
| Figure 3 | `fig3_main` | `fig3_cross_hop.py` |
| Figure 4 | `fig4_main` | `fig4_auc_vs_nf.py` |
| Figure 5 | `fig7_segregation` | `fig_segregation.py` |
| Figure 6 | `fig6_runtime` | `fig6_runtime.py` |
| Figure 8 | `fig2_bias_vs_fairness` | `fig2_bias_vs_fairness.py` |
| Figure 9 | `fig3_cross_hop` | `fig3_cross_hop.py` |
| Figure 10 | `fig4_auc_vs_nf` | `fig4_auc_vs_nf.py` |
| Figure 11 | `fig9_nb_nf` | `fig9_nb_nf.py` |
| Figure 12 | `fig3_delta` | `fig3_cross_hop.py --delta` |
| Figure 13 | `fig5_alpha` | `fig5_alpha.py` |
| Figure 14 | `fig8_pareto` | `fig8_pareto.py` |
| Figure 15 | `fig12_segregation_n2v` | `fig_segregation.py --models N2V` |
| Table 2 | `table1c.tex` | `tables.py` |
| Table 3 (values at n = 500) | `table3.tex` | `tables.py` |
| Table 5 | `table2.tex` | `tables.py` |
| Table 6 | `table1.tex` | `tables.py` |
| Table 7 | `table1m.tex` | `tables.py` |
| Table 8 | `table4.tex` | `tables.py` |
| Table 9 | `table5.tex` | `tables.py` |

Figures 1 and 7 are drawings. The statistics of Table 1 are printed by
`run_structure.py` and stored in `results/<dataset>/target_k.json`.

## Data

All graphs are included in `data/` and restricted to their largest connected
component when loaded.

| Dataset | File | Source |
|---|---|---|
| Polblogs | `polblogs/polblogs.gml` | Adamic & Glance (2005) |
| Facebook | `facebook/107.edges`, `107.feat` | SNAP ego-Facebook, ego-network 107 (McAuley & Leskovec, 2012) |
| Pokec | `pokec_zn/pokec_n_289.graphml` | ego-network of the Pokec-n graph of Dai & Wang (2021) |
| Citeseer | `citeseer/citeseer.edges`, `.node_labels` | Network Repository (Rossi & Ahmed, 2015); see `readme.html` |
| Deezer | `deezer/deezer-europe.mat` | Deezer Europe (Rozemberczki & Sarkar, 2020) |
| Synthetic | generated | stochastic block model, `khopfair/datasets.py` |

## Third-party code

`vendor/` holds the authors' reference implementations, driven by
`khopfair/baselines.py` rather than reimplemented. They are unmodified; the
files the experiments do not use (datasets, examples, other methods) were
removed.

- DeBayes (Buyl & De Bie, 2020): <https://github.com/aida-ugent/DeBayes>, license in `vendor/DeBayes/LICENSE`.
- EDITS (Dong et al., 2022): <https://github.com/yushundong/EDITS>.
- FairMILE (He et al., 2023): <https://github.com/heyuntian/FairMILE>.
- Graphair (Ling et al., 2023), from the DIG library: <https://github.com/divelab/DIG>, GPL-3.0, license in `vendor/DIG/LICENSE`.

UGE (Wang et al., 2022) is reimplemented in `khopfair/baselines.py` on the GCN
encoder of this repository; Appendix C of the paper details the adaptations of
every baseline.
