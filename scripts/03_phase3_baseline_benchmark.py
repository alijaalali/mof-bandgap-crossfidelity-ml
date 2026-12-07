import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor,
    GradientBoostingRegressor, HistGradientBoostingRegressor,
    AdaBoostRegressor, BaggingRegressor,
)
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    median_absolute_error, mean_absolute_percentage_error, max_error,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
PROCESSED = DATA_DIR / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

SEED = 42


def smape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom = np.where(denom == 0, 1e-9, denom)
    return float(np.mean(np.abs(y_pred - y_true) / denom) * 100.0)


def msle(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    y_true_c = np.clip(y_true, a_min=0, a_max=None)
    y_pred_c = np.clip(y_pred, a_min=0, a_max=None)
    return float(np.mean((np.log1p(y_true_c) - np.log1p(y_pred_c)) ** 2))


def mase(y_true, y_pred, y_train):
    y_true, y_pred, y_train = (np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float),
                                np.asarray(y_train, dtype=float))
    naive_pred = np.mean(y_train)
    naive_mae = np.mean(np.abs(y_train - naive_pred))
    if naive_mae == 0:
        return None
    return float(np.mean(np.abs(y_true - y_pred)) / naive_mae)


def make_regressors():
    return {
        "RandomForest": (RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), False),
        "ExtraTrees": (ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), False),
        "GradientBoosting": (GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=SEED), False),
        "HistGradientBoosting": (HistGradientBoostingRegressor(random_state=SEED), False),
        "XGBoost": (xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                      random_state=SEED, n_jobs=-1), False),
        "LightGBM": (lgb.LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                        random_state=SEED, n_jobs=-1, verbosity=-1), False),
        "AdaBoost": (AdaBoostRegressor(n_estimators=200, random_state=SEED), False),
        "Bagging": (BaggingRegressor(n_estimators=100, random_state=SEED, n_jobs=-1), False),
        "DecisionTree": (DecisionTreeRegressor(max_depth=10, random_state=SEED), False),
        "Ridge": (Ridge(alpha=1.0, random_state=SEED), True),
        "ElasticNet": (ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=SEED), True),
        "SVR": (SVR(kernel="rbf"), True),
        "KNeighbors": (KNeighborsRegressor(n_neighbors=9), True),
        "MLP": (MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=800,
                              random_state=SEED, early_stopping=True), True),
    }


MAGPIE_PREFIX = "magpie_"
STRUCTURAL_COLS = ["natoms", "pld", "lcd", "density", "volume", "spacegroup_number"]
COMPOSITION_EXTRA_COLS = ["has_tm3d", "n_tm3d_species"]
LEAKAGE_COLS_EXCLUDED = ["is_open_shell_pbe"]


def get_feature_cols(df, feature_set="combined"):
    magpie = [c for c in df.columns if c.startswith(MAGPIE_PREFIX)]
    structural = [c for c in STRUCTURAL_COLS if c in df.columns]
    comp_extra = [c for c in COMPOSITION_EXTRA_COLS if c in df.columns]
    if feature_set == "composition_only":
        return magpie + comp_extra
    elif feature_set == "structural_only":
        return structural
    elif feature_set == "combined":
        return magpie + comp_extra + structural
    raise ValueError(feature_set)


def fit_eval(name, model, needs_scaling, Xtr, ytr, Xtr_s, Xte, Xte_s, yte):
    t0 = time.time()
    X_fit = Xtr_s if needs_scaling else Xtr
    X_pred = Xte_s if needs_scaling else Xte
    model.fit(X_fit, ytr)
    pred = model.predict(X_pred)
    elapsed = time.time() - t0
    try:
        mape = float(mean_absolute_percentage_error(yte, pred))
    except Exception:
        mape = None
    out = {
        "MAE": float(mean_absolute_error(yte, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(yte, pred))),
        "R2": float(r2_score(yte, pred)),
        "median_absolute_error": float(median_absolute_error(yte, pred)),
        "MAPE": mape,
        "SMAPE": smape(yte, pred),
        "MSLE": msle(yte, pred),
        "MASE": mase(yte, pred, ytr),
        "max_error": float(max_error(yte, pred)),
        "train_seconds": round(elapsed, 2),
    }
    return out, pred


def prep_split(df, target_col, feature_set="combined", test_size=0.2):
    feats = get_feature_cols(df, feature_set)
    sub = df.dropna(subset=[target_col]).copy()
    train, test = train_test_split(sub, test_size=test_size, random_state=SEED)
    Xtr = train[feats].astype(float).fillna(0.0).values
    ytr = train[target_col].astype(float).values
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test[target_col].astype(float).values
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
    return feats, train, test, Xtr, ytr, Xtr_s, Xte, yte, Xte_s


def run_benchmark_task(name, df, target_col, published_metrics):
    feats, train, test, Xtr, ytr, Xtr_s, Xte, yte, Xte_s = prep_split(df, target_col)
    results = {"task": name, "n_train": len(ytr), "n_test": len(yte), "n_features": len(feats),
               "n_models": 0, "published_reference": published_metrics, "models": {}}
    test_predictions = {}
    for mname, (model, needs_scaling) in make_regressors().items():
        metrics, pred = fit_eval(mname, model, needs_scaling, Xtr, ytr, Xtr_s, Xte, Xte_s, yte)
        results["models"][mname] = metrics
        test_predictions[mname] = pred
    results["n_models"] = len(results["models"])
    return results, test, yte, test_predictions


def run_ablation(name, df, target_col):
    """Analysis A: composition-only vs structural-only vs combined, 3 model families."""
    sub_models = {
        "RandomForest": make_regressors()["RandomForest"],
        "LightGBM": make_regressors()["LightGBM"],
        "Ridge": make_regressors()["Ridge"],
    }
    out = {"task": name, "feature_sets": {}}
    for fset in ["composition_only", "structural_only", "combined"]:
        feats, train, test, Xtr, ytr, Xtr_s, Xte, yte, Xte_s = prep_split(df, target_col, feature_set=fset)
        fset_out = {"n_features": len(feats), "models": {}}
        for mname, (model, needs_scaling) in sub_models.items():
            metrics, _ = fit_eval(mname, model, needs_scaling, Xtr, ytr, Xtr_s, Xte, Xte_s, yte)
            fset_out["models"][mname] = {"MAE": metrics["MAE"], "RMSE": metrics["RMSE"], "R2": metrics["R2"]}
        out["feature_sets"][fset] = fset_out
    return out


def run_openshell_breakdown(name, test_df, yte, pred, is_open_shell_col):
    """Analysis B: split already-made RandomForest test predictions by open-shell status."""
    mask_open = test_df[is_open_shell_col].astype(str).str.lower().isin(["true", "1"]).values
    out = {"task": name, "n_open_shell": int(mask_open.sum()), "n_closed_shell": int((~mask_open).sum())}
    for label, mask in [("open_shell", mask_open), ("closed_shell", ~mask_open)]:
        if mask.sum() == 0:
            continue
        yt, yp = yte[mask], pred[mask]
        out[label] = {
            "MAE": float(mean_absolute_error(yt, yp)),
            "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
            "R2": float(r2_score(yt, yp)) if mask.sum() > 1 else None,
            "n": int(mask.sum()),
        }
    return out


def run_learning_curve(name, df, target_col, fractions=(0.1, 0.2, 0.4, 0.6, 0.8, 1.0)):
    """Analysis C: training-set-size vs test MAE, RandomForest + LightGBM."""
    feats = get_feature_cols(df, "combined")
    sub = df.dropna(subset=[target_col]).copy()
    train_full, test = train_test_split(sub, test_size=0.2, random_state=SEED)
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test[target_col].astype(float).values

    curve = {"task": name, "points": []}
    rng = np.random.RandomState(SEED)
    n_full = len(train_full)
    for frac in fractions:
        n_sub = max(20, int(round(n_full * frac)))
        idx = rng.choice(n_full, size=min(n_sub, n_full), replace=False)
        sub_train = train_full.iloc[idx]
        Xtr = sub_train[feats].astype(float).fillna(0.0).values
        ytr = sub_train[target_col].astype(float).values
        point = {"frac": frac, "n_train": len(ytr)}
        for mname in ["RandomForest", "LightGBM"]:
            model, _ = make_regressors()[mname]
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            point[f"{mname}_MAE"] = float(mean_absolute_error(yte, pred))
        curve["points"].append(point)
    return curve


def main():
    full = pd.read_csv(DATA_DIR / "qmof_full_pbe_features.csv", low_memory=False)
    multi = pd.read_csv(DATA_DIR / "qmof_multifidelity_features.csv", low_memory=False)

    all_results = []
    all_predictions = {}

    tasks = [
        ("PBE_full20k", full, "bandgap_pbe",
         {"model": "CGCNN (Rosen et al. 2021, Matter)", "test_MAE_eV": 0.270,
          "note": "80/20 split of QMOF v13, ~18-20k structures; also ALIGNN (JARVIS leaderboard) "
                  "MAE 0.2019 eV, XGBoost 0.3421 eV, RandomForest 0.3618 eV -- all GNN/structure-graph "
                  "or literature baselines on the full PBE set, not the composition+cheap-structural "
                  "descriptor set used here."}),
        ("PBE_multifidelity_subset", multi, "bandgap_pbe",
         {"note": "same model family as above, but restricted to the 10,718-structure four-fidelity "
                  "subset, for a matched-structure comparison against HLE17/HSE06*/HSE06 below."}),
        ("HLE17_multifidelity_subset", multi, "bandgap_hle17", {}),
        ("HSE06star_multifidelity_subset", multi, "bandgap_hse06_10hf", {}),
        ("HSE06_multifidelity_subset", multi, "bandgap_hse06", {}),
    ]

    for name, df, target, pub in tasks:
        print(f"=== Benchmark task: {name} (target={target}) ===")
        results, test_df, yte, preds = run_benchmark_task(name, df, target, pub)
        all_results.append(results)
        all_predictions[name] = (test_df, yte, preds)
        best = min(results["models"].items(), key=lambda kv: kv[1]["MAE"])
        print(f"  best model: {best[0]}  MAE={best[1]['MAE']:.4f} eV  R2={best[1]['R2']:.3f}")

    print("\n=== Analysis A: feature-set ablation ===")
    ablation_results = []
    for name, df, target, _ in tasks:
        abl = run_ablation(name, df, target)
        ablation_results.append(abl)
        for fset, fset_out in abl["feature_sets"].items():
            rf_mae = fset_out["models"]["RandomForest"]["MAE"]
            print(f"  {name:32s} {fset:18s} RandomForest MAE={rf_mae:.4f} eV "
                  f"(n_features={fset_out['n_features']})")

    print("\n=== Analysis B: open-shell vs closed-shell stratified breakdown (RandomForest) ===")
    openshell_results = []
    for name in ["PBE_multifidelity_subset", "HLE17_multifidelity_subset",
                 "HSE06star_multifidelity_subset", "HSE06_multifidelity_subset"]:
        test_df, yte, preds = all_predictions[name]
        breakdown = run_openshell_breakdown(name, test_df, yte, preds["RandomForest"], "is_open_shell_pbe")
        openshell_results.append(breakdown)
        print(f"  {name}: open-shell MAE={breakdown.get('open_shell', {}).get('MAE')}, "
              f"closed-shell MAE={breakdown.get('closed_shell', {}).get('MAE')}")

    print("\n=== Analysis C: learning curve (RandomForest, LightGBM) on HSE06 ===")
    curve = run_learning_curve("HSE06_multifidelity_subset", multi, "bandgap_hse06")
    for pt in curve["points"]:
        print(f"  n_train={pt['n_train']:5d}  RF_MAE={pt['RandomForest_MAE']:.4f}  "
              f"LGBM_MAE={pt['LightGBM_MAE']:.4f}")

    out = {
        "benchmark": all_results,
        "feature_ablation": ablation_results,
        "openshell_breakdown": openshell_results,
        "learning_curve": curve,
    }
    out_path = PROCESSED / "phase3_baseline_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
