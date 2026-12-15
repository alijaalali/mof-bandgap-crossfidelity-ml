# Chemistry-resolved failure of cross-fidelity band-gap transfer in MOFs

Scripts used to extract and classify the QMOF multi-fidelity dataset, benchmark
machine-learning models on in-distribution band-gap prediction, run the
PBE-to-HSE06 cross-fidelity transfer experiment, test and explain where that
transfer fails, and compare a single-fidelity training design against a
mixed-fidelity one.

See `data/sources.md` for where the raw QMOF archive comes from. The derived
tables used directly by every script here (`data/qmof_full_pbe.csv`,
`data/qmof_multifidelity.csv`, and their feature-augmented versions) are
included, since QMOF is released under a CC BY 4.0 license.

## Pipeline order

1. `01_extract_and_classify.py` -- builds the full-PBE and four-fidelity
   tables from the raw QMOF CSV, and the open-shell / 3d-transition-metal
   classification columns.
2. `02_build_features.py` -- adds 132 Magpie composition descriptors to
   both tables.
3. `03_phase3_baseline_benchmark.py` -- 14-model in-distribution benchmark
   on all five tasks, plus a feature-set ablation and a learning curve.
4. `04_phase4_cross_fidelity_transfer.py` -- the core PBE-to-HSE06 transfer
   experiment: naive reuse, a global shift baseline, and a trained
   calibration, across nine label budgets, plus the full 14-model
   comparison at full budget.
5. `05_phase5_failure_mode_and_uncertainty.py` -- formal open-shell vs.
   closed-shell significance test, within-model and cross-model
   uncertainty signals, and selective abstention.
6. `06_phase6_sensitivity_and_attribution.py` -- permutation importance,
   SHAP, partial dependence, a binned sensitivity approximation, a
   hyperparameter sweep, UQ calibration, and PCA.
7. `09_phase6a_sobol_saltelli.py` -- a Saltelli-sampled Sobol global
   sensitivity analysis, superseding the binned approximation in script 06.
8. `07_phase6_robustness_ood_tradeoffs.py` -- leave-one-metal-out
   extrapolation, noise robustness, a leakage/subgroup audit, worst-case
   inspection, bias-variance decomposition, a Pareto-frontier comparison,
   and computational scaling.
9. `08_phase7_mixed_vs_single_source.py` -- the single-fidelity vs.
   mixed-fidelity source comparison.
10. `10_generate_figures.py` -- the seven main-text figures.
11. `11_si_figures.py` -- the seven Supporting Information figures.
12. `12_multitask_and_influence.py` -- a multi-task joint-fidelity
    prediction ablation against the single-task baselines, and a
    Cook's-distance influence-cleaning check on the main HSE06 task,
    refitting with the most influential training rows removed.
13. `13_schematic_figure.py` -- produces the study-design overview figure.
14. `14_parity_scatter.py` -- predicted-vs-true parity scatter for the
    full-budget calibrated transfer model, colored by open-shell vs.
    closed-shell status.

Run in this order from the top-level project directory; each script reads
from `data/` and writes to `data/processed/`.

## Requirements

Python 3.11; numpy, pandas, scikit-learn, scipy, matplotlib, xgboost,
lightgbm, shap, SALib, pymatgen, matminer.
