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

COLOR_SINGLE = "#4C72B0"
COLOR_MIXED = "#DD8452"
COLOR_OPEN = "#C44E52"
COLOR_CLOSED = "#4C72B0"
COLOR_NAIVE = "#8172B2"
COLOR_SHIFT = "#8C8C8C"
COLOR_ML = "#4C72B0"


def load(name):
    with open(PROCESSED / name) as f:
        return json.load(f)


def figure_1_budget_curve():
    p7 = load("phase7_single_vs_mixed_source_results.json")

    FULL_BUDGET_N = 8574

    def norm_budget(b):
        return FULL_BUDGET_N if b == "full" else b

    def agg(records, model="RandomForest"):
        raw_budgets = sorted({r["budget"] for r in records}, key=norm_budget)
        means, los, his = [], [], []
        for b in raw_budgets:
            vals = [r["mae"][model] for r in records if r["budget"] == b]
            means.append(np.mean(vals))
            los.append(np.min(vals))
            his.append(np.max(vals))
        budgets_num = np.array([norm_budget(b) for b in raw_budgets], dtype=float)
        return budgets_num, np.array(means), np.array(los), np.array(his)

    bs, m_single, lo_s, hi_s = agg(p7["single_source"])
    bm, m_mixed, lo_m, hi_m = agg(p7["mixed_source"])

    bs_plot = np.where(bs == 0, 1, bs)
    bm_plot = np.where(bm == 0, 1, bm)

    fig, ax = plt.subplots(1, 1, figsize=(4.6, 3.4))
    ax.plot(bs_plot, m_single, "-o", color=COLOR_SINGLE, label="Single-fidelity source (this pipeline)",
            markersize=4, linewidth=1.4)
    ax.fill_between(bs_plot, lo_s, hi_s, color=COLOR_SINGLE, alpha=0.15)
    ax.plot(bm_plot, m_mixed, "-s", color=COLOR_MIXED, label="Mixed-fidelity source (GeSS-style pooling)",
            markersize=4, linewidth=1.4)
    ax.fill_between(bm_plot, lo_m, hi_m, color=COLOR_MIXED, alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel("Real HSE06 labels available (budget)")
    ax.set_ylabel("Test MAE (eV)")
    ax.set_xticks([1, 20, 50, 100, 250, 500, 1000, 2000, 4000, 8574])
    ax.set_xticklabels(["0\n(zero-shot)", "20", "50", "100", "250", "500", "1000", "2000", "4000", "full\n(8574)"],
                        fontsize=6.5, rotation=0)
    ax.axvspan(20, 100, color="gray", alpha=0.08)
    ax.text(42, 0.58, "realistic\nscreening\nregime", ha="center", fontsize=6.5, style="italic")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.set_title("RandomForest; shaded band = min-max across 5 repeats", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig1_budget_curve.pdf")
    plt.close(fig)


def figure_2_openshell_gap():
    p5 = load("phase5_failure_mode_results.json")
    ml = p5["ml_model_formal_test"]
    naive = p5["naive_pbe_formal_test"]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))

    for ax, block, title in [(axes[0], ml, "(a) ML calibration (full budget)"),
                              (axes[1], naive, "(b) Naive PBE reuse (no calibration)")]:
        groups = ["closed_shell", "open_shell"]
        labels = [f"Closed-shell\n(n={p5['n_closed_shell']})", f"Open-shell\n(n={p5['n_open_shell']})"]
        colors = [COLOR_CLOSED, COLOR_OPEN]
        points = [block[f"mae_{g}"]["point"] for g in groups]
        los = [block[f"mae_{g}"]["CI95"][0] for g in groups]
        his = [block[f"mae_{g}"]["CI95"][1] for g in groups]
        err_lo = [p - l for p, l in zip(points, los)]
        err_hi = [h - p for h, p in zip(his, points)]
        x = np.arange(2)
        ax.bar(x, points, color=colors, width=0.55, yerr=[err_lo, err_hi], capsize=4,
               error_kw={"linewidth": 1.1})
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel("Test MAE (eV)" if ax is axes[0] else "")
        ax.set_title(title, fontsize=8)
        p = block["p_value"]
        ptxt = f"Mann-Whitney p = {p:.1e}" if p >= 1e-300 else "Mann-Whitney p < 1e-300"
        ax.text(0.5, 0.95, ptxt, transform=ax.transAxes, ha="center", va="top", fontsize=6.8)

    fig.suptitle("Open-shell 3d-TM MOFs show significantly larger PBE→HSE06 transfer error",
                  fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIGDIR / "fig2_openshell_gap.pdf")
    plt.close(fig)


def figure_3_uq_calibration():
    p6a = load("phase6a_sensitivity_attribution_results.json")
    bins = p6a["uq_calibration_bins"]
    pred_unc = [b["mean_predicted_uncertainty"] for b in bins]
    actual_mae = [b["mean_actual_abs_error"] for b in bins]

    fig, ax = plt.subplots(1, 1, figsize=(3.4, 3.0))
    ax.plot(pred_unc, actual_mae, "-o", color=COLOR_ML, markersize=4.5)
    lims = [0, max(max(pred_unc), max(actual_mae)) * 1.08]
    ax.plot(lims, lims, "--", color="gray", linewidth=1, label="Perfect calibration")
    floor = p6a["aleatoric_floor_proxy"]["MAE"]
    ax.axhline(floor, color=COLOR_OPEN, linestyle=":", linewidth=1.1,
               label=f"Aleatoric floor ({floor:.3f} eV)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Mean predicted uncertainty\n(RF tree-spread, decile bin)")
    ax.set_ylabel("Mean actual |error| (eV)")
    ax.legend(frameon=False, fontsize=6.8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig3_uq_calibration.pdf")
    plt.close(fig)


def figure_4_sobol():
    path = PROCESSED / "phase6a_sobol_saltelli_results.json"
    if not path.exists():
        print("  [skip] fig4_sobol: phase6a_sobol_saltelli_results.json not found yet")
        return
    with open(path) as f:
        d = json.load(f)
    feats = d["varied_features"]
    s1 = [d["S1_first_order"][f] for f in feats]
    s1e = [d["S1_conf"][f] for f in feats]
    st = [d["ST_total_order"][f] for f in feats]
    ste = [d["ST_conf"][f] for f in feats]
    order = np.argsort(st)[::-1]
    feats = [feats[i] for i in order]
    s1 = [s1[i] for i in order]
    s1e = [s1e[i] for i in order]
    st = [st[i] for i in order]
    ste = [ste[i] for i in order]
    nice = {"bandgap_pbe": "PBE band gap", "net_magmom_pbe": "PBE net magmom",
            "natoms": "N atoms", "pld": "PLD", "lcd": "LCD", "density": "Density"}
    labels = [nice.get(f, f.replace("magpie_", "")) for f in feats]

    fig, ax = plt.subplots(1, 1, figsize=(4.4, 3.2))
    y = np.arange(len(feats))
    ax.barh(y - 0.18, s1, height=0.32, xerr=s1e, color="#4C72B0", label="First-order $S_1$", capsize=2)
    ax.barh(y + 0.18, st, height=0.32, xerr=ste, color="#DD8452", label="Total-order $S_T$", capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Sobol sensitivity index")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.set_title("Saltelli-sampled Sobol indices\n(N=4096 base samples)", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig4_sobol_sensitivity.pdf")
    plt.close(fig)


def figure_5_pca():
    p6a = load("phase6a_sensitivity_attribution_results.json")
    pca = p6a["pca_open_vs_closed"]
    ev = p6a["pca_explained_variance"]

    fig, ax = plt.subplots(1, 1, figsize=(3.6, 3.2))
    for grp, color, label in [("closed", COLOR_CLOSED, "Closed-shell"), ("open", COLOR_OPEN, "Open-shell")]:
        x = pca[f"PC1_{grp}_mean"]
        yv = pca[f"PC2_{grp}_mean"]
        ax.scatter([x], [yv], color=color, s=60, label=label, zorder=3, edgecolor="k", linewidth=0.5)
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% var.)")
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}% var.)")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.legend(frameon=False, fontsize=7.5)
    ax.set_title("Group means in PC space\n(large within-group spread, not shown here)", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig5_pca_groupmeans.pdf")
    plt.close(fig)


def figure_6_pareto():
    p6b = load("phase6b_robustness_ood_tradeoffs_results.json")
    all_pts = p6b["pareto_frontier"]["all_points"]
    front = p6b["pareto_frontier"]["pareto_front"]
    front_models = {p["model"] for p in front}

    fig, ax = plt.subplots(1, 1, figsize=(4.2, 3.2))
    for p in all_pts:
        on_front = p["model"] in front_models
        ax.scatter(p["train_seconds"], p["MAE"],
                   color=COLOR_ML if on_front else "#AAAAAA",
                   s=45 if on_front else 30, zorder=3 if on_front else 2,
                   edgecolor="k" if on_front else "none", linewidth=0.6)
        if p["model"] == "ExtraTrees":
            ax.annotate(p["model"], (p["train_seconds"], p["MAE"]), fontsize=6.3,
                        xytext=(-32, -10), textcoords="offset points")
        elif on_front or p["model"] == "LightGBM":
            ax.annotate(p["model"], (p["train_seconds"], p["MAE"]), fontsize=6.3,
                        xytext=(4, 4), textcoords="offset points")
    front_sorted = sorted(front, key=lambda p: p["train_seconds"])
    ax.plot([p["train_seconds"] for p in front_sorted], [p["MAE"] for p in front_sorted],
            "--", color=COLOR_ML, linewidth=1, zorder=1)
    ax.set_xscale("log")
    ax.set_xlabel("Training time (s, log scale)")
    ax.set_ylabel("Test MAE (eV)")
    ax.set_title("Pareto frontier: accuracy vs. training cost\n(14-model roster, full budget)", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig6_pareto_frontier.pdf")
    plt.close(fig)


def figure_7_lomo():
    p6b = load("phase6b_robustness_ood_tradeoffs_results.json")
    lomo = p6b["lomo_transfer"]
    lomo = sorted(lomo, key=lambda r: r["ML_MAE"])
    metals = [r["held_out_metal"] for r in lomo]
    maes = [r["ML_MAE"] for r in lomo]
    ns = [r["n_held"] for r in lomo]
    in_dist = 0.2069

    fig, ax = plt.subplots(1, 1, figsize=(4.4, 3.0))
    x = np.arange(len(metals))
    ax.bar(x, maes, color=COLOR_ML)
    ax.axhline(in_dist, color=COLOR_OPEN, linestyle="--", linewidth=1.1,
               label=f"In-distribution MAE ({in_dist:.3f} eV)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\n(n={n})" for m, n in zip(metals, ns)], fontsize=7)
    ax.set_ylabel("Held-out MAE (eV)")
    ax.set_title("Leave-one-3d-TM-metal-out transfer error", fontsize=8)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig7_lomo_bar.pdf")
    plt.close(fig)


if __name__ == "__main__":
    figure_1_budget_curve()
    figure_2_openshell_gap()
    figure_3_uq_calibration()
    figure_4_sobol()
    figure_5_pca()
    figure_6_pareto()
    figure_7_lomo()
    print("Done. Figures written to:", FIGDIR)
