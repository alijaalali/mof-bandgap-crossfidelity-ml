import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
PROCESSED = DATA_DIR / "processed"

SEED = 42
TARGET_COL = "bandgap_hse06"
SOURCE_COL = "bandgap_pbe"
N_BOOTSTRAP = 2000

STRUCTURAL_COLS = ["natoms", "pld", "lcd", "density", "volume", "spacegroup_number"]
COMPOSITION_EXTRA_COLS = ["has_tm3d", "n_tm3d_species"]
PBE_AUGMENTED_EXTRA_COLS = ["bandgap_pbe", "net_magmom_pbe"]


def pbe_augmented_features(df):
    magpie = [c for c in df.columns if c.startswith("magpie_")]
    return magpie + STRUCTURAL_COLS + COMPOSITION_EXTRA_COLS + PBE_AUGMENTED_EXTRA_COLS


def bootstrap_mae_diff(abs_err, mask_open, n_boot=N_BOOTSTRAP, seed=SEED):
    rng = np.random.RandomState(seed)
    n = len(abs_err)
    idx_open = np.where(mask_open)[0]
    idx_closed = np.where(~mask_open)[0]
    diffs, mae_open_s, mae_closed_s = [], [], []
    for _ in range(n_boot):
        bo = rng.choice(idx_open, size=len(idx_open), replace=True)
        bc = rng.choice(idx_closed, size=len(idx_closed), replace=True)
        mo = abs_err[bo].mean()
        mc = abs_err[bc].mean()
        mae_open_s.append(mo)
        mae_closed_s.append(mc)
        diffs.append(mo - mc)
    diffs = np.array(diffs)
    return {
        "mae_open_shell": {"point": float(abs_err[idx_open].mean()),
                            "CI95": [float(np.percentile(mae_open_s, 2.5)), float(np.percentile(mae_open_s, 97.5))]},
        "mae_closed_shell": {"point": float(abs_err[idx_closed].mean()),
                              "CI95": [float(np.percentile(mae_closed_s, 2.5)), float(np.percentile(mae_closed_s, 97.5))]},
        "mae_difference_open_minus_closed": {
            "point": float(abs_err[idx_open].mean() - abs_err[idx_closed].mean()),
            "CI95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "excludes_zero": bool(np.percentile(diffs, 2.5) > 0 or np.percentile(diffs, 97.5) < 0),
        },
    }


def main():
    df = pd.read_csv(DATA_DIR / "qmof_multifidelity_features.csv", low_memory=False)
    df = df.dropna(subset=[TARGET_COL, SOURCE_COL])
    feats = pbe_augmented_features(df)

    train_pool, test = train_test_split(df, test_size=0.2, random_state=SEED)
    Xtr = train_pool[feats].astype(float).fillna(0.0).values
    ytr = train_pool[TARGET_COL].astype(float).values
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test[TARGET_COL].astype(float).values
    pbe_te = test[SOURCE_COL].astype(float).values
    mask_open = test["is_open_shell_pbe"].astype(str).str.lower().isin(["true", "1"]).values

    print(f"Test set: n={len(test)}, open-shell={mask_open.sum()}, closed-shell={(~mask_open).sum()}")

    et = ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
    et.fit(Xtr, ytr)
    pred_et = et.predict(Xte)
    abs_err_et = np.abs(pred_et - yte)
    abs_err_naive = np.abs(pbe_te - yte)

    print("\n=== Analysis 1: formal test, ML (ExtraTrees) transfer error, open- vs closed-shell ===")
    u_ml, p_ml = mannwhitneyu(abs_err_et[mask_open], abs_err_et[~mask_open], alternative="two-sided")
    boot_ml = bootstrap_mae_diff(abs_err_et, mask_open)
    print(f"  Mann-Whitney U={u_ml:.1f}, p={p_ml:.6g}")
    print(f"  MAE open-shell  = {boot_ml['mae_open_shell']['point']:.4f}  CI95={boot_ml['mae_open_shell']['CI95']}")
    print(f"  MAE closed-shell= {boot_ml['mae_closed_shell']['point']:.4f}  CI95={boot_ml['mae_closed_shell']['CI95']}")
    print(f"  difference (open-closed) = {boot_ml['mae_difference_open_minus_closed']['point']:.4f}  "
          f"CI95={boot_ml['mae_difference_open_minus_closed']['CI95']}  "
          f"excludes_zero={boot_ml['mae_difference_open_minus_closed']['excludes_zero']}")

    print("\n=== Analysis 1b: same test, naive-PBE-reuse baseline ===")
    u_naive, p_naive = mannwhitneyu(abs_err_naive[mask_open], abs_err_naive[~mask_open], alternative="two-sided")
    boot_naive = bootstrap_mae_diff(abs_err_naive, mask_open)
    print(f"  Mann-Whitney U={u_naive:.1f}, p={p_naive:.6g}")
    print(f"  difference (open-closed) = {boot_naive['mae_difference_open_minus_closed']['point']:.4f}  "
          f"CI95={boot_naive['mae_difference_open_minus_closed']['CI95']}")

    print("\n=== Analysis 2: RandomForest per-tree prediction spread as uncertainty ===")
    rf = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
    rf.fit(Xtr, ytr)
    pred_rf = rf.predict(Xte)
    abs_err_rf = np.abs(pred_rf - yte)
    tree_preds = np.stack([t.predict(Xte) for t in rf.estimators_], axis=0)
    rf_uncertainty = tree_preds.std(axis=0)

    spearman_rho_rf = pd.Series(rf_uncertainty).corr(pd.Series(abs_err_rf), method="spearman")
    auc_rf_openshell = roc_auc_score(mask_open.astype(int), rf_uncertainty)
    print(f"  Spearman(uncertainty, |error|) = {spearman_rho_rf:.3f}")
    print(f"  ROC-AUC(uncertainty predicts open-shell, label never used in training) = {auc_rf_openshell:.3f}")

    print("\n=== Analysis 3: cross-model disagreement as uncertainty ===")
    scaler = StandardScaler().fit(Xtr)
    ridge = Ridge(alpha=1.0, random_state=SEED).fit(scaler.transform(Xtr), ytr)
    lgbm = lgb.LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                              random_state=SEED, n_jobs=-1, verbosity=-1).fit(Xtr, ytr)
    pred_ridge = ridge.predict(scaler.transform(Xte))
    pred_lgbm = lgbm.predict(Xte)
    ensemble_preds = np.stack([pred_et, pred_rf, pred_lgbm, pred_ridge], axis=0)
    disagreement = ensemble_preds.std(axis=0)
    ensemble_mean_pred = ensemble_preds.mean(axis=0)
    abs_err_ensemble = np.abs(ensemble_mean_pred - yte)

    spearman_rho_dis = pd.Series(disagreement).corr(pd.Series(abs_err_ensemble), method="spearman")
    auc_dis_openshell = roc_auc_score(mask_open.astype(int), disagreement)
    print(f"  Spearman(cross-model disagreement, |error|) = {spearman_rho_dis:.3f}")
    print(f"  ROC-AUC(disagreement predicts open-shell) = {auc_dis_openshell:.3f}")

    print("\n=== Analysis 4: selective abstention ===")
    abstention_results = {}
    for sig_name, uncertainty, err, base_pred_err in [
        ("rf_tree_spread", rf_uncertainty, abs_err_rf, abs_err_rf),
        ("cross_model_disagreement", disagreement, abs_err_ensemble, abs_err_ensemble),
    ]:
        sig_out = []
        order = np.argsort(-uncertainty)
        for frac in [0.0, 0.1, 0.2, 0.3]:
            n_abstain = int(round(frac * len(uncertainty)))
            abstain_idx = order[:n_abstain]
            keep_idx = order[n_abstain:]
            retained_mae = float(err[keep_idx].mean()) if len(keep_idx) else None
            abstained_open_frac = float(mask_open[abstain_idx].mean()) if n_abstain else None
            sig_out.append({
                "abstain_fraction": frac, "n_abstained": n_abstain,
                "retained_MAE": retained_mae,
                "abstained_open_shell_fraction": abstained_open_frac,
                "base_rate_open_shell_fraction": float(mask_open.mean()),
            })
        abstention_results[sig_name] = sig_out
        print(f"  signal={sig_name}")
        for row in sig_out:
            print(f"    abstain={row['abstain_fraction']:.0%}  retained_MAE={row['retained_MAE']:.4f}  "
                  f"abstained_open_shell_frac={row['abstained_open_shell_fraction']}  "
                  f"(base_rate={row['base_rate_open_shell_fraction']:.3f})")

    out = {
        "n_test": len(test), "n_open_shell": int(mask_open.sum()), "n_closed_shell": int((~mask_open).sum()),
        "ml_model_formal_test": {
            "mann_whitney_U": float(u_ml), "p_value": float(p_ml), **boot_ml,
        },
        "naive_pbe_formal_test": {
            "mann_whitney_U": float(u_naive), "p_value": float(p_naive), **boot_naive,
        },
        "uncertainty_rf_tree_spread": {
            "spearman_vs_abs_error": float(spearman_rho_rf),
            "roc_auc_vs_open_shell": float(auc_rf_openshell),
        },
        "uncertainty_cross_model_disagreement": {
            "spearman_vs_abs_error": float(spearman_rho_dis),
            "roc_auc_vs_open_shell": float(auc_dis_openshell),
        },
        "abstention": abstention_results,
    }
    out_path = PROCESSED / "phase5_failure_mode_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
