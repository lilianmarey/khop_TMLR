#!/usr/bin/env bash
# Runs every experiment of the paper, then rebuilds its figures and tables.
#
#   bash reproduce.sh                 # everything, 10 seeds
#   SEEDS="0 1" bash reproduce.sh     # a quicker partial run
#
# Results are written to results/, figures and tables to figures/out/.
# Every script skips outputs that already exist, so the run can be resumed.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
SEGREGATION_DATASETS="polblogs facebook pokec citeseer"

# 1. Graph structure: orders K, NB^(k) and target hops (Table 1), rewiring
#    (Section 6.2), toy graphs (Appendix B).
$PY experiments/run_structure.py
$PY experiments/run_rewiring.py
$PY experiments/run_toy.py

# 2. Per seed: the 11 link predictors (MORAL has its own line), alpha selection on validation, then the
#    per-target, aggregated and SP post-processings, and Section 6.5.
for SEED in $SEEDS; do
    $PY experiments/run_models.py      --seeds "$SEED"
    $PY experiments/run_models.py      --seeds "$SEED" --models MORAL
    $PY experiments/run_validation.py  --seeds "$SEED"
    $PY experiments/run_postprocess.py --seeds "$SEED"
    $PY experiments/run_weighted.py    --seeds "$SEED"
    $PY experiments/run_dyadic_post.py --seeds "$SEED"
    $PY experiments/run_postprocess_heldout.py --seeds "$SEED" --models GCN
    for MODEL in GCN SAGE N2V; do
        $PY experiments/run_segregation.py --datasets $SEGREGATION_DATASETS \
            --model "$MODEL" --seeds "$SEED"
    done
    $PY experiments/run_segregation.py --datasets $SEGREGATION_DATASETS --model GCN \
        --seeds "$SEED" --strategies baseline_FairWalk baseline_DeBayes baseline_CrossWalk \
        baseline_UGE baseline_EDITS baseline_FairMILE baseline_Graphair baseline_MORAL
done

# 3. Runtimes (Section 6.6). Deezer needs about 40 GB of RAM.
$PY experiments/run_scalability.py --post-ks 1 2 3 4 5 6

# 4. Controls and robustness checks (Sections 6.1 to 6.5, Appendices D to F).
$PY experiments/run_rewiring_random_null.py
$PY experiments/diag_random_null_summary.py
$PY experiments/diag_distance_shift.py
$PY experiments/diag_alpha_criterion.py
$PY experiments/diag_composition_nf.py
$PY experiments/diag_scale_postprocessed.py
$PY experiments/diag_heldout_baselines.py
$PY experiments/diag_sensitivity_min_size.py
$PY experiments/diag_segregation_endpoints.py
$PY experiments/run_recommendation_budget.py
# Trade-off curves of Figure 18: a denser alpha grid for the post-processings, and the
# baselines that have one over their own fairness parameter (retrains them).
$PY experiments/run_frontiers.py
$PY experiments/worked_example.py

# 5. Figures and tables of the paper.
$PY figures/tables.py
$PY figures/fig2_bias_vs_fairness.py --datasets polblogs facebook pokec citeseer \
    --columns 4 --panel-height 1.55 --legend-on-top --name fig2_main
$PY figures/fig3_cross_hop.py --delta --datasets polblogs facebook citeseer --layout stacked \
    --width 4.0 --panel-height 1.55 --cell-font 4.6 --name fig3_main_delta
$PY figures/fig4_auc_vs_nf.py --datasets polblogs pokec citeseer --panel-height 1.35 \
    --name fig4_main
$PY figures/fig_reach.py --model GCN
$PY figures/fig_reach.py --model SAGE --row-height 1.08
$PY figures/fig_utility.py --model GCN
$PY figures/fig_structural_controls.py
$PY figures/fig_segregation.py --row-height 0.9 --name fig7_segregation
$PY figures/fig6_runtime.py
$PY figures/fig2_bias_vs_fairness.py
$PY figures/fig3_cross_hop.py
$PY figures/fig4_auc_vs_nf.py
$PY figures/fig9_nb_nf.py
$PY figures/fig3_cross_hop.py --delta --name fig3_delta
$PY figures/fig5_alpha.py
$PY figures/fig8_pareto.py
$PY figures/fig_segregation.py --models N2V --row-height 1.3 --name fig12_segregation_n2v

# 6. Check the numbers stated in the paper against the results.
$PY experiments/check_claims.py
