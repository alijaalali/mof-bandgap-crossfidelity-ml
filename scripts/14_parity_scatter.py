import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
PROCESSED = DATA_DIR / "processed"
FIGDIR = BASE / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET_COL = "bandgap_hse06"
SOURCE_COL = "bandgap_pbe"

STRUCTURAL_COLS = ["natoms", "pld", "lcd", "density", "volume", "spacegroup_number"]
COMPOSITION_EXTRA_COLS = ["has_tm3d", "n_tm3d_species"]
PBE_AUGMENTED_EXTRA_COLS = ["bandgap_pbe", "net_magmom_pbe"]


def pbe_augmented_features(df):
    magpie = [c for c in df.columns if c.startswith("magpie_")]
    return magpie + STRUCTURAL_COLS + COMPOSITION_EXTRA_COLS + PBE_AUGMENTED_EXTRA_COLS


def main():
    df = pd.read_csv(DATA_DIR / "qmof_multifidelity_features.csv", low_memory=False)
    df = df.dropna(subset=[TARGET_COL, SOURCE_COL])
    feats = pbe_augmented_features(df)

    train_pool, test = train_test_split(df, test_size=0.2, random_state=SEED)
    Xtr = train_pool[feats].astype(float).fillna(0.0).values
    ytr = train_pool[TARGET_COL].astype(float).values
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test[TARGET_COL].astype(float).values
    mask_open = test["is_open_shell_pbe"].astype(str).str.lower().isin(["true", "1"]).values

    et = ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
    et.fit(Xtr, ytr)
    pred = et.predict(Xte)
    abs_err = np.abs(pred - yte)

    mae_open = mean_absolute_error(yte[mask_open], pred[mask_open])
    mae_closed = mean_absolute_error(yte[~mask_open], pred[~mask_open])
    u, p = mannwhitneyu(abs_err[mask_open], abs_err[~mask_open], alternative="two-sided")

    print(f"n_test={len(test)}  n_open={mask_open.sum()}  n_closed={(~mask_open).sum()}")
    print(f"MAE open-shell  = {mae_open:.4f} eV")
    print(f"MAE closed-shell= {mae_closed:.4f} eV")
    print(f"Mann-Whitney p  = {p:.4g}")

    out_csv = PROCESSED / "fig_parity_scatter_points.csv"
    pd.DataFrame({
        "true_hse06_eV": yte,
        "pred_hse06_eV": pred,
        "abs_error_eV": abs_err,
        "is_open_shell": mask_open,
    }).to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "font.family": "serif",
        "pdf.fonttype": 42,
    })

    COLOR_OPEN = "#C44E52"
    COLOR_CLOSED = "#4C72B0"

    fig, ax = plt.subplots(1, 1, figsize=(4.6, 4.3))
    ax.scatter(yte[~mask_open], pred[~mask_open], s=10, alpha=0.45, color=COLOR_CLOSED,
               edgecolors="none", label=f"Closed-shell (n={int((~mask_open).sum())}, MAE={mae_closed:.3f} eV)")
    ax.scatter(yte[mask_open], pred[mask_open], s=14, alpha=0.65, color=COLOR_OPEN,
               edgecolors="none", label=f"Open-shell 3$d$-TM (n={int(mask_open.sum())}, MAE={mae_open:.3f} eV)")

    lo = min(yte.min(), pred.min()) - 0.1
    hi = max(yte.max(), pred.max()) + 0.1
    ax.plot([lo, hi], [lo, hi], "--", color="black", linewidth=1.0, label="$y=x$")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("True HSE06 band gap (eV)")
    ax.set_ylabel("Predicted HSE06 band gap (eV)")
    ax.legend(loc="upper left", frameon=True, fontsize=8)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()

    out_png = FIGDIR / "fig_parity_scatter.png"
    out_pdf = FIGDIR / "fig_parity_scatter.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Wrote {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
