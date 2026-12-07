import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path("/glade/work/ajalali/24 - MOFBandGap-CrossFidelity-ML-project")
PROCESSED = BASE / "data" / "processed"
FIGDIR = BASE / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "font.family": "serif",
    "pdf.fonttype": 42,
})

COLOR_RF = "#4C72B0"
COLOR_LGBM = "#DD8452"
COLOR_RIDGE = "#55A868"


def load(name):
    with open(PROCESSED / name) as f:
        return json.load(f)


def fig_learning_curve():
    p3 = load("phase3_baseline_results.json")
    lc = p3["learning_curve"]
    n = [pt["n_train"] for pt in lc["points"]]
    rf = [pt["RandomForest_MAE"] for pt in lc["points"]]
    lgbm = [pt["LightGBM_MAE"] for pt in lc["points"]]

    fig, ax = plt.subplots(1, 1, figsize=(4.2, 3.2))
    ax.plot(n, rf, "-o", color=COLOR_RF, label="RandomForest", markersize=4.5)
    ax.plot(n, lgbm, "-s", color=COLOR_LGBM, label="LightGBM", markersize=4.5)
    ax.set_xlabel("Training-set size")
    ax.set_ylabel("Test MAE (eV)")
    ax.set_title("HSE06 in-distribution task", fontsize=8)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGDIR / "figs1_learning_curve.pdf")
    plt.close(fig)


def fig_feature_ablation():
    p3 = load("phase3_baseline_results.json")
    tasks = p3["feature_ablation"]
    labels = {"PBE_full20k": "PBE\n(full)", "PBE_multifidelity_subset": "PBE\n(subset)",
              "HLE17_multifidelity_subset": "HLE17", "HSE06star_multifidelity_subset": "HSE06*",
              "HSE06_multifidelity_subset": "HSE06"}
    names = [t["task"] for t in tasks]
    comp = [t["feature_sets"]["composition_only"]["models"]["RandomForest"]["MAE"] for t in tasks]
    struct = [t["feature_sets"]["structural_only"]["models"]["RandomForest"]["MAE"] for t in tasks]
    comb = [t["feature_sets"]["combined"]["models"]["RandomForest"]["MAE"] for t in tasks]

    x = np.arange(len(names))
    width = 0.26
    fig, ax = plt.subplots(1, 1, figsize=(5.2, 3.2))
    ax.bar(x - width, comp, width, label="Composition only", color=COLOR_RF)
    ax.bar(x, struct, width, label="Structural only", color=COLOR_LGBM)
    ax.bar(x + width, comb, width, label="Combined", color=COLOR_RIDGE)
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(n, n) for n in names], fontsize=7)
    ax.set_ylabel("Test MAE (eV), RandomForest")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGDIR / "figs2_feature_ablation.pdf")
    plt.close(fig)


def fig_hyperparameter_sensitivity():
    p6a = load("phase6a_sensitivity_attribution_results.json")
    hp = p6a["hyperparameter_sweep"]
    rf = hp["RandomForest"]
    lgbm = hp["LightGBM"]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    ax = axes[0]
    depths = sorted({r["max_depth"] if r["max_depth"] is not None else "None" for r in rf}, key=str)
    for d in depths:
        pts = [r for r in rf if (r["max_depth"] if r["max_depth"] is not None else "None") == d]
        pts = sorted(pts, key=lambda r: r["n_estimators"])
        ax.plot([p["n_estimators"] for p in pts], [p["MAE"] for p in pts], "-o", markersize=3.5,
                label=f"max_depth={d}")
    ax.set_xlabel("n_estimators")
    ax.set_ylabel("Test MAE (eV)")
    ax.set_title("(a) RandomForest", fontsize=8)
    ax.legend(frameon=False, fontsize=6.3)

    ax = axes[1]
    lrs = sorted({r["learning_rate"] for r in lgbm})
    for lr in lrs:
        pts = [r for r in lgbm if r["learning_rate"] == lr]
        pts = sorted(pts, key=lambda r: r["n_estimators"])
        ax.plot([p["n_estimators"] for p in pts], [p["MAE"] for p in pts], "-s", markersize=3.5,
                label=f"learning_rate={lr}")
    ax.set_xlabel("n_estimators")
    ax.set_title("(b) LightGBM", fontsize=8)
    ax.legend(frameon=False, fontsize=6.3)

    fig.tight_layout()
    fig.savefig(FIGDIR / "figs3_hyperparameter_sensitivity.pdf")
    plt.close(fig)


def fig_shap_summary():
    p6a = load("phase6a_sensitivity_attribution_results.json")
    shap_top = p6a["shap_top10"]
    nice = {"bandgap_pbe": "PBE band gap", "net_magmom_pbe": "PBE net magmom",
            "natoms": "N atoms", "has_tm3d": "Has 3d-TM"}
    items = sorted(shap_top.items(), key=lambda kv: kv[1])
    labels = [nice.get(k, k.replace("magpie_MagpieData ", "")) for k, v in items]
    vals = [v for k, v in items]

    fig, ax = plt.subplots(1, 1, figsize=(4.6, 3.4))
    ax.barh(range(len(labels)), vals, color=COLOR_RF)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Mean |SHAP value| (eV)")
    ax.set_title("ExtraTrees, full-budget transfer model\n(n=500 test subsample)", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGDIR / "figs4_shap_summary.pdf")
    plt.close(fig)


def fig_partial_dependence():
    p6a = load("phase6a_sensitivity_attribution_results.json")
    pdp = p6a["partial_dependence"]
    nice = {"bandgap_pbe": "PBE band gap (eV)", "net_magmom_pbe": "PBE net magmom"}

    fig, axes = plt.subplots(1, len(pdp), figsize=(3.0 * len(pdp), 2.8))
    if len(pdp) == 1:
        axes = [axes]
    for ax, (feat, d) in zip(axes, pdp.items()):
        ax.plot(d["grid"], d["average"], color=COLOR_RF, linewidth=1.5)
        ax.set_xlabel(nice.get(feat, feat.replace("magpie_MagpieData ", "")), fontsize=7.5)
        ax.set_ylabel("Predicted HSE06 (eV)" if ax is axes[0] else "")
    fig.tight_layout()
    fig.savefig(FIGDIR / "figs5_partial_dependence.pdf")
    plt.close(fig)


def fig_noise_robustness():
    p6b = load("phase6b_robustness_ood_tradeoffs_results.json")
    nr = p6b["noise_robustness"]
    sigma = [r["noise_sigma_eV"] for r in nr]
    mae = [r["MAE"] for r in nr]

    fig, ax = plt.subplots(1, 1, figsize=(3.6, 3.0))
    ax.plot(sigma, mae, "-o", color=COLOR_RF, markersize=4.5)
    ax.set_xlabel("Injected PBE noise, $\\sigma$ (eV)")
    ax.set_ylabel("Test MAE (eV)")
    fig.tight_layout()
    fig.savefig(FIGDIR / "figs6_noise_robustness.pdf")
    plt.close(fig)


def fig_computational_scaling():
    p6b = load("phase6b_robustness_ood_tradeoffs_results.json")
    cs = p6b["computational_scaling"]
    fig, ax = plt.subplots(1, 1, figsize=(3.8, 3.0))
    for model, color, marker in [("RandomForest", COLOR_RF, "-o"), ("LightGBM", COLOR_LGBM, "-s")]:
        pts = sorted([r for r in cs if r["model"] == model], key=lambda r: r["n_train"])
        ax.plot([p["n_train"] for p in pts], [p["train_seconds"] for p in pts], marker, color=color,
                label=model, markersize=4.5)
    ax.set_yscale("log")
    ax.set_xlabel("Training-set size")
    ax.set_ylabel("Training time (s, log scale)")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGDIR / "figs7_computational_scaling.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_learning_curve()
    fig_feature_ablation()
    fig_hyperparameter_sensitivity()
    fig_shap_summary()
    fig_partial_dependence()
    fig_noise_robustness()
    fig_computational_scaling()
    print("Done. SI figures written to:", FIGDIR)
