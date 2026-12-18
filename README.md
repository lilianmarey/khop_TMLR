# Beyond Dyadic Fairness: Distance-Aware Bias in Graph Link Prediction

Code for the paper by Lilian Marey, Tiphaine Viard and Charlotte Laclau,
published in *Transactions on Machine Learning Research* (12/2026).
[Paper on OpenReview](https://openreview.net/forum?id=1Si3qAU2Au)

The paper introduces **k-hop fairness**, which conditions the fairness
assessment of link prediction on the graph distance between nodes. It comes
with a predictive gap `NF^(k)`, a structural bias `NB^(k)`, and a
model-agnostic post-processing that mitigates `NF^(k)` at one distance or at
all of them at once (`NF~`).

## Citation

```bibtex
@article{marey2026beyond,
  title   = {Beyond Dyadic Fairness: Distance-Aware Bias in Graph Link Prediction},
  author  = {Marey, Lilian and Viard, Tiphaine and Laclau, Charlotte},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2026},
  url     = {https://openreview.net/forum?id=1Si3qAU2Au}
}
```

## Acknowledgments

This work was supported by the French National Research Agency (ANR) under grant ANR-23-CE23-0026 (project ReFAIR).



## Layout

```
khopfair/        the library
  config.py        every protocol constant: seeds, splits, alpha grid, target hops...
  datasets.py      dataset loaders and toy graphs
  splits.py        80/20 edge splits and negative sampling, shared by all methods
  khop.py          k-hop indicator matrices: exact (sparse) and differentiable (Eq. 1)
  metrics.py       NF^(k), its scale-free and composition-controlled variants, NB^(k), SP, EO, AUC, Hits@K
  predictors.py    N2V, GCN, SAGE and the shared logistic head
  baselines.py     FairWalk, CrossWalk, DeBayes, UGE, EDITS, FairMILE, Graphair
  moral.py         MORAL: decoupled group-pair GCNs and greedy KL merge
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
| `experiments/run_rewiring_random_null.py`, `diag_random_null_summary.py` | random edge addition, correlations on levels and on steps (Figure 21) |
| `experiments/run_toy.py` | toy graphs vs. assortativity (Appendix B, Table 3) |
| `experiments/run_models.py` | 3 link predictors and 8 fairness-aware baselines (`--models MORAL` for the last one), scored and evaluated |
| `experiments/run_validation.py` | choice of alpha on a validation split, for the three post-processings |
| `experiments/run_postprocess.py` | post-processing at each target hop (Section 6.3) |
| `experiments/run_weighted.py` | aggregated post-processing on `NF~` (Section 6.4) |
| `experiments/run_dyadic_post.py` | SP post-processing baseline (Section 6.4) |
| `experiments/run_segregation.py` | segregated nodes under recommendations (Section 6.5) |
| `experiments/run_scalability.py` | runtimes, including Deezer (Section 6.6) |
| `experiments/run_postprocess_heldout.py`, `diag_heldout_baselines.py` | corrections fitted on half of the k-hop pairs (Table 13) |
| `experiments/run_recommendation_budget.py` | recommendations with a budget per node (Section 6.5, Figures 5, 23 and 24, Table 16) |
| `experiments/run_frontiers.py` | trade-off curves between AUC and the gaps, over alpha and over the baselines' own fairness parameter (Figure 18) |
| `experiments/diag_composition_nf.py` | reference predictors, scale-free and composition-controlled gaps, MORAL on a common scale (Appendix D, Figures 9 to 11; Table 5) |
| `experiments/diag_scale_postprocessed.py` | score scale and utility by group after post-processing (Tables 14 and 17) |
| `experiments/diag_segregation_endpoints.py` | nodes freed by each edge-addition strategy and held-out edges among the top pairs (Section 6.5, Appendices F.4 and F.5) |
| `experiments/diag_sensitivity_min_size.py` | small k-hop neighborhoods (Figure 22) |
| `experiments/diag_distance_shift.py`, `diag_alpha_criterion.py` | training distance of held-out edges (Appendix F.5), criterion of alpha (Appendix E) |
| `experiments/worked_example.py` | numbers of the worked example (Appendix C, Table 4) |
| `experiments/check_claims.py` | checks the numbers stated in the paper against `results/` |

The slowest parts are DeBayes, which runs on CPU and scales poorly with the
number of nodes, and the scalability study on Deezer, which needs about 40 GB
of RAM.

## Figures and tables

`reproduce.sh` ends by writing them to `figures/out/` (PDF and PNG for figures,
LaTeX fragments for tables).

| Paper | Output file | Script |
|---|---|---|
| Figure 2 | `fig2_main` | `fig2_bias_vs_fairness.py` (options in `reproduce.sh`) |
| Figure 3 | `fig3_main_delta` | `fig3_cross_hop.py --delta` |
| Figure 4 | `fig4_main` | `fig4_auc_vs_nf.py` |
| Figure 5 | `fig_reach_GCN` | `fig_reach.py --model GCN` |
| Figure 6 | `fig6_runtime` | `fig6_runtime.py` |
| Figure 9 | `figD_profiles` | `fig_structural_controls.py` |
| Figure 10 | `figD_floor` | `fig_structural_controls.py` |
| Figure 11 | `figD_correlations` | `fig_structural_controls.py` |
| Figure 12 | `fig2_bias_vs_fairness` | `fig2_bias_vs_fairness.py` |
| Figure 13 | `fig3_cross_hop` | `fig3_cross_hop.py` |
| Figure 14 | `fig4_auc_vs_nf` | `fig4_auc_vs_nf.py` |
| Figure 15 | `fig9_nb_nf` | `fig9_nb_nf.py` |
| Figure 16 | `fig3_delta` | `fig3_cross_hop.py --delta` |
| Figure 17 | `fig5_alpha` | `fig5_alpha.py` |
| Figure 18 | `fig8_pareto` | `fig8_pareto.py` |
| Figure 19 | `fig7_segregation` | `fig_segregation.py` |
| Figure 20 | `fig12_segregation_n2v` | `fig_segregation.py --models N2V` |
| Figure 21 | `figF_crosshop` | `fig_structural_controls.py` |
| Figure 22 | `figF_min_size` | `fig_structural_controls.py` |
| Figure 23 | `fig_reach_SAGE` | `fig_reach.py --model SAGE` |
| Figure 24 | `fig_utility_GCN` | `fig_utility.py --model GCN` |
| Table 2 | `table1c.tex` | `tables.py` |
| Table 3 (values at n = 500) | `table3.tex` | `tables.py` |
| Table 5 | `tablemoral.tex` | `tables.py` |
| Table 7 | `table2.tex` | `tables.py` |
| Table 8 | `table1.tex` | `tables.py` |
| Table 9 | `table1m.tex` | `tables.py` |
| Table 10 | `table4.tex` | `tables.py` |
| Table 11 | `table5.tex` | `tables.py` |
| Table 12 | `tableleak.tex` | `tables.py` |
| Table 13 | `tableheldout.tex` | `tables.py` |
| Table 14 | `tablescale.tex` | `tables.py` |
| Table 15 | `tablematched.tex` | `tables.py` |
| Table 16 | `tablebudget.tex` | `tables.py` |
| Table 17 | `tableaucgroup.tex` | `tables.py` |

Figures 1, 7 and 8 are drawings. The statistics of Table 1 are printed by
`run_structure.py` and stored in `results/<dataset>/target_k.json`.

Post-processing on a GPU is not exactly reproducible: refitting it moves the reach
of Section 6.5 by a few points on a seed, and the rank-based gap on Synthetic by up
to 0.28 (Appendix F.5). The other results are read from the stored runs.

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
encoder of this repository; Appendix E of the paper details the adaptations of
every baseline.
