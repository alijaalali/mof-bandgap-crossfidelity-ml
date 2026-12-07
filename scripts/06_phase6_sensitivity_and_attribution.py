import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb
import shap

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
PROCESSED = DATA_DIR / "processed"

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

    et = ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    rf = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)

    print("=== A1: local finite-difference perturbation sensitivity (ExtraTrees) ===")
    key_feats = ["bandgap_pbe", "net_magmom_pbe", "natoms", "pld", "lcd", "density"] + \
                [f for f in feats if f.startswith("magpie_")][:3]
    perturb_results = {}
    base_pred = et.predict(Xte)
    for f in key_feats:
        j = feats.index(f)
        col_std = Xtr[:, j].std()
        delta = max(col_std * 0.01, 1e-6)
        Xte_pert = Xte.copy()
        Xte_pert[:, j] = Xte_pert[:, j] + delta
        pred_pert = et.predict(Xte_pert)
        elasticity = np.abs(pred_pert - base_pred) / delta
        perturb_results[f] = {"mean_abs_sensitivity_per_unit": float(elasticity.mean()),
                               "std": float(elasticity.std()), "perturbation_delta": float(delta)}
        print(f"  {f:28s} d(pred)/d(feature) ~ {elasticity.mean():.4f} +/- {elasticity.std():.4f}  "
              f"(perturbed by {delta:.4g})")

    print("\n=== A2: binned main-effect global sensitivity ('poor man's Sobol'), top features ===")
    var_total = base_pred.var()
    sobol_approx = {}
    for f in key_feats:
        j = feats.index(f)
        col = Xte[:, j]
        if np.unique(col).size < 3:
            sobol_approx[f] = None
            print(f"  {f}: skipped (near-constant feature, <3 unique values)")
            continue
        try:
            bins = pd.qcut(col, q=10, duplicates="drop")
            bin_means = pd.Series(base_pred).groupby(bins, observed=True).mean()
            bin_counts = pd.Series(base_pred).groupby(bins, observed=True).count()
            bin_counts = bin_counts[bin_counts > 0]
            bin_means = bin_means.loc[bin_counts.index]
            weighted_var = np.average((bin_means - base_pred.mean()) ** 2, weights=bin_counts)
            s_i = float(weighted_var / var_total) if var_total > 0 else None
        except (ValueError, ZeroDivisionError):
            s_i = None
        sobol_approx[f] = s_i
        print(f"  {f:28s} approx first-order S_i = {s_i:.4f}" if s_i is not None else f"  {f}: skipped (degenerate bins)")

    print("\n=== A3: hyperparameter sensitivity sweep (RandomForest, LightGBM) ===")
    hp_sweep = {"RandomForest": [], "LightGBM": []}
    for n_est in [50, 100, 300, 600]:
        for max_depth in [None, 10, 20]:
            m = RandomForestRegressor(n_estimators=n_est, max_depth=max_depth, random_state=SEED, n_jobs=-1)
            m.fit(Xtr, ytr)
            mae = float(mean_absolute_error(yte, m.predict(Xte)))
            hp_sweep["RandomForest"].append({"n_estimators": n_est, "max_depth": max_depth, "MAE": mae})
    for n_est in [50, 100, 300, 600]:
        for lr in [0.01, 0.05, 0.1]:
            m = lgb.LGBMRegressor(n_estimators=n_est, learning_rate=lr, max_depth=6,
                                   random_state=SEED, n_jobs=-1, verbosity=-1)
            m.fit(Xtr, ytr)
            mae = float(mean_absolute_error(yte, m.predict(Xte)))
            hp_sweep["LightGBM"].append({"n_estimators": n_est, "learning_rate": lr, "MAE": mae})
    rf_maes = [r["MAE"] for r in hp_sweep["RandomForest"]]
    lgbm_maes = [r["MAE"] for r in hp_sweep["LightGBM"]]
    print(f"  RandomForest MAE range across {len(rf_maes)} configs: [{min(rf_maes):.4f}, {max(rf_maes):.4f}] "
          f"(spread={max(rf_maes)-min(rf_maes):.4f})")
    print(f"  LightGBM     MAE range across {len(lgbm_maes)} configs: [{min(lgbm_maes):.4f}, {max(lgbm_maes):.4f}] "
          f"(spread={max(lgbm_maes)-min(lgbm_maes):.4f})")

    print("\n=== B: feature-group ablation -- PBE band gap vs PBE magnetic moment ===")
    group_ablation = {}
    base_cols = [c for c in feats if c not in PBE_AUGMENTED_EXTRA_COLS]
    for drop_name, drop_cols in [
        ("full_set", []),
        ("without_pbe_bandgap", ["bandgap_pbe"]),
        ("without_pbe_magmom", ["net_magmom_pbe"]),
        ("without_both_pbe_outputs", PBE_AUGMENTED_EXTRA_COLS),
    ]:
        use_cols = [c for c in feats if c not in drop_cols]
        Xtr_g = train_pool[use_cols].astype(float).fillna(0.0).values
        Xte_g = test[use_cols].astype(float).fillna(0.0).values
        m = ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1).fit(Xtr_g, ytr)
        mae = float(mean_absolute_error(yte, m.predict(Xte_g)))
        group_ablation[drop_name] = mae
        print(f"  {drop_name:28s} MAE={mae:.4f} eV")

    print("\n=== C1: permutation importance cross-model agreement (transfer task) ===")
    scaler = StandardScaler().fit(Xtr)
    ridge = Ridge(alpha=1.0, random_state=SEED).fit(scaler.transform(Xtr), ytr)
    lgbm = lgb.LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                              random_state=SEED, n_jobs=-1, verbosity=-1).fit(Xtr, ytr)

    imp_et = permutation_importance(et, Xte, yte, n_repeats=10, random_state=SEED, n_jobs=1).importances_mean
    imp_rf = permutation_importance(rf, Xte, yte, n_repeats=10, random_state=SEED, n_jobs=1).importances_mean
    imp_lgbm = permutation_importance(lgbm, Xte, yte, n_repeats=10, random_state=SEED, n_jobs=1).importances_mean
    imp_ridge = permutation_importance(ridge, scaler.transform(Xte), yte, n_repeats=10,
                                        random_state=SEED, n_jobs=1).importances_mean

    imp_df = pd.DataFrame({"feature": feats, "ExtraTrees": imp_et, "RandomForest": imp_rf,
                            "LightGBM": imp_lgbm, "Ridge": imp_ridge})
    rho_et_rf = imp_df["ExtraTrees"].corr(imp_df["RandomForest"], method="spearman")
    rho_et_lgbm = imp_df["ExtraTrees"].corr(imp_df["LightGBM"], method="spearman")
    rho_et_ridge = imp_df["ExtraTrees"].corr(imp_df["Ridge"], method="spearman")
    print(f"  Spearman(ExtraTrees, RandomForest) = {rho_et_rf:.3f}")
    print(f"  Spearman(ExtraTrees, LightGBM)     = {rho_et_lgbm:.3f}")
    print(f"  Spearman(ExtraTrees, Ridge)        = {rho_et_ridge:.3f}")
    top5_et = imp_df.nlargest(5, "ExtraTrees")["feature"].tolist()
    top5_ridge = imp_df.nlargest(5, "Ridge")["feature"].tolist()
    print(f"  Top-5 (ExtraTrees): {top5_et}")
    print(f"  Top-5 (Ridge):      {top5_ridge}")
    print(f"  Overlap top-5 ExtraTrees vs Ridge: {len(set(top5_et) & set(top5_ridge))}/5")

    print("\n=== C2: SHAP (TreeExplainer, ExtraTrees), global feature ranking ===")
    explainer = shap.TreeExplainer(et)
    shap_sample = Xte[:500]
    shap_values = explainer.shap_values(shap_sample)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_rank = pd.Series(mean_abs_shap, index=feats).sort_values(ascending=False)
    print("  Top 10 features by mean |SHAP value| (n=500 test subsample):")
    for f, v in shap_rank.head(10).items():
        print(f"    {f:28s} {v:.4f}")

    print("\n=== C3: partial dependence, top 3 SHAP-ranked features ===")
    pdp_results = {}
    for f in shap_rank.head(3).index:
        j = feats.index(f)
        pd_result = partial_dependence(et, Xte, [j], kind="average", grid_resolution=15)
        pdp_results[f] = {"grid": pd_result["grid_values"][0].tolist(),
                           "average": pd_result["average"][0].tolist()}
        rng = pd_result["average"][0].max() - pd_result["average"][0].min()
        print(f"  {f:28s} PDP range (predicted HSE06 swing) = {rng:.4f} eV")

    print("\n=== D: UQ calibration curve + epistemic/aleatoric split ===")
    tree_preds = np.stack([t.predict(Xte) for t in rf.estimators_], axis=0)
    rf_uncertainty = tree_preds.std(axis=0)
    rf_pred = rf.predict(Xte)
    abs_err_rf = np.abs(rf_pred - yte)

    n_bins = 10
    bin_edges = np.quantile(rf_uncertainty, np.linspace(0, 1, n_bins + 1))
    calibration = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        m = (rf_uncertainty >= lo) & (rf_uncertainty <= hi) if i == n_bins - 1 else \
            (rf_uncertainty >= lo) & (rf_uncertainty < hi)
        if m.sum() == 0:
            continue
        calibration.append({"bin": i, "mean_predicted_uncertainty": float(rf_uncertainty[m].mean()),
                             "mean_actual_abs_error": float(abs_err_rf[m].mean()), "n": int(m.sum())})
    print("  Calibration bins (predicted uncertainty vs. actual |error|), low->high uncertainty:")
    for row in calibration:
        print(f"    bin {row['bin']}: pred_unc={row['mean_predicted_uncertainty']:.4f}  "
              f"actual_MAE={row['mean_actual_abs_error']:.4f}  n={row['n']}")

    lowest_bin_mask = rf_uncertainty <= bin_edges[1]
    aleatoric_floor_mae = float(abs_err_rf[lowest_bin_mask].mean())
    aleatoric_floor_std = float(abs_err_rf[lowest_bin_mask].std())
    print(f"  Aleatoric-floor proxy (lowest-uncertainty decile): MAE={aleatoric_floor_mae:.4f}, "
          f"std={aleatoric_floor_std:.4f} -- even the model's MOST confident predictions carry this much "
          f"irreducible-looking error, a floor epistemic uncertainty cannot explain away.")

    print("\n=== E: PCA of the feature space ===")
    scaler_pca = StandardScaler().fit(Xtr)
    X_all_scaled = scaler_pca.transform(np.vstack([Xtr, Xte]))
    pca = PCA(n_components=5, random_state=SEED).fit(X_all_scaled)
    explained = pca.explained_variance_ratio_
    print(f"  Explained variance, first 5 PCs: {[round(float(x), 3) for x in explained]}")
    test_pca = pca.transform(scaler_pca.transform(Xte))
    pc1_open = test_pca[mask_open, 0]
    pc1_closed = test_pca[~mask_open, 0]
    pc2_open = test_pca[mask_open, 1]
    pc2_closed = test_pca[~mask_open, 1]
    print(f"  PC1: open-shell mean={pc1_open.mean():.3f} (std={pc1_open.std():.3f}), "
          f"closed-shell mean={pc1_closed.mean():.3f} (std={pc1_closed.std():.3f})")
    print(f"  PC2: open-shell mean={pc2_open.mean():.3f} (std={pc2_open.std():.3f}), "
          f"closed-shell mean={pc2_closed.mean():.3f} (std={pc2_closed.std():.3f})")

    out = {
        "perturbation_sensitivity": perturb_results,
        "sobol_approx": sobol_approx,
        "hyperparameter_sweep": hp_sweep,
        "feature_group_ablation": group_ablation,
        "permutation_importance_agreement": {
            "spearman_ET_RF": float(rho_et_rf), "spearman_ET_LightGBM": float(rho_et_lgbm),
            "spearman_ET_Ridge": float(rho_et_ridge),
            "top5_ExtraTrees": top5_et, "top5_Ridge": top5_ridge,
        },
        "shap_top10": shap_rank.head(10).to_dict(),
        "partial_dependence": pdp_results,
        "uq_calibration_bins": calibration,
        "aleatoric_floor_proxy": {"MAE": aleatoric_floor_mae, "std": aleatoric_floor_std},
        "pca_explained_variance": explained.tolist(),
        "pca_open_vs_closed": {
            "PC1_open_mean": float(pc1_open.mean()), "PC1_closed_mean": float(pc1_closed.mean()),
            "PC2_open_mean": float(pc2_open.mean()), "PC2_closed_mean": float(pc2_closed.mean()),
        },
    }
    out_path = PROCESSED / "phase6a_sensitivity_attribution_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
