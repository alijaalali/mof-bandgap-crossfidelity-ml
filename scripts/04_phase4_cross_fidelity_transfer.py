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
    median_absolute_error, mean_absolute_percentage_error,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")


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


def full_metrics(y_true, y_pred, y_train):
    try:
        mape = float(mean_absolute_percentage_error(y_true, y_pred))
    except Exception:
        mape = None
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "median_absolute_error": float(median_absolute_error(y_true, y_pred)),
        "MAPE": mape,
        "SMAPE": smape(y_true, y_pred),
        "MSLE": msle(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train),
    }


BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
PROCESSED = DATA_DIR / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET_COL = "bandgap_hse06"
SOURCE_COL = "bandgap_pbe"

BUDGETS = [20, 50, 100, 250, 500, 1000, 2000, 4000, "full"]
N_REPEATS_SMALL_BUDGET = 5


def full_regressor_roster():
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


def budget_curve_models():
    """Representative 3-family subset used across every budget level."""
    r = full_regressor_roster()
    return {"RandomForest": r["RandomForest"], "LightGBM": r["LightGBM"], "Ridge": r["Ridge"]}


PBE_AUGMENTED_EXTRA_COLS = ["bandgap_pbe", "net_magmom_pbe"]
STRUCTURAL_COLS = ["natoms", "pld", "lcd", "density", "volume", "spacegroup_number"]
COMPOSITION_EXTRA_COLS = ["has_tm3d", "n_tm3d_species"]


def pbe_augmented_features(df):
    magpie = [c for c in df.columns if c.startswith("magpie_")]
    return magpie + STRUCTURAL_COLS + COMPOSITION_EXTRA_COLS + PBE_AUGMENTED_EXTRA_COLS


def fit_eval(model, needs_scaling, Xtr, ytr, Xte, yte, scaler=None, extended=False):
    t0 = time.time()
    if needs_scaling:
        X_fit, X_pred = scaler.transform(Xtr), scaler.transform(Xte)
    else:
        X_fit, X_pred = Xtr, Xte
    model.fit(X_fit, ytr)
    pred = model.predict(X_pred)
    elapsed = time.time() - t0
    if extended:
        out = full_metrics(yte, pred, ytr)
    else:
        out = {
            "MAE": float(mean_absolute_error(yte, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(yte, pred))),
            "R2": float(r2_score(yte, pred)),
        }
    out["train_seconds"] = round(elapsed, 2)
    return out, pred


def main():
    df = pd.read_csv(DATA_DIR / "qmof_multifidelity_features.csv", low_memory=False)
    df = df.dropna(subset=[TARGET_COL, SOURCE_COL])

    feats = pbe_augmented_features(df)
    train_pool, test = train_test_split(df, test_size=0.2, random_state=SEED)
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test[TARGET_COL].astype(float).values
    pbe_te = test[SOURCE_COL].astype(float).values

    naive_metrics = full_metrics(yte, pbe_te, train_pool[TARGET_COL].astype(float).values)
    naive_mae, naive_rmse, naive_r2 = naive_metrics["MAE"], naive_metrics["RMSE"], naive_metrics["R2"]
    print(f"Naive-PBE baseline (no learning): MAE={naive_mae:.4f} eV, RMSE={naive_rmse:.4f}, R2={naive_r2:.3f}")

    n_pool = len(train_pool)
    print(f"Training pool: {n_pool} rows, test set: {len(test)} rows")

    budget_results = []
    rng = np.random.RandomState(SEED)

    for budget in BUDGETS:
        n_repeats = 1 if budget == "full" else N_REPEATS_SMALL_BUDGET
        n_sub = n_pool if budget == "full" else min(budget, n_pool)
        for rep in range(n_repeats):
            if budget == "full":
                sample = train_pool
            else:
                idx = rng.choice(n_pool, size=n_sub, replace=False)
                sample = train_pool.iloc[idx]

            Xtr = sample[feats].astype(float).fillna(0.0).values
            ytr = sample[TARGET_COL].astype(float).values
            pbe_tr = sample[SOURCE_COL].astype(float).values

            shift = float(np.mean(ytr - pbe_tr))
            shift_pred = pbe_te + shift
            shift_metrics = {
                "MAE": float(mean_absolute_error(yte, shift_pred)),
                "RMSE": float(np.sqrt(mean_squared_error(yte, shift_pred))),
                "R2": float(r2_score(yte, shift_pred)),
            }

            scaler = StandardScaler().fit(Xtr)
            ml_metrics = {}
            for mname, (model, needs_scaling) in budget_curve_models().items():
                metrics, _ = fit_eval(model, needs_scaling, Xtr, ytr, Xte, yte, scaler)
                ml_metrics[mname] = metrics

            budget_results.append({
                "budget": budget, "n_train": n_sub, "repeat": rep,
                "global_shift": shift_metrics,
                "ml": ml_metrics,
            })
        best_ml_mae = np.mean([r["ml"]["RandomForest"]["MAE"] for r in budget_results if r["budget"] == budget])
        print(f"budget={budget!s:>6}  n_train={n_sub:5d}  "
              f"global_shift_MAE={np.mean([r['global_shift']['MAE'] for r in budget_results if r['budget']==budget]):.4f}  "
              f"RandomForest_MAE={best_ml_mae:.4f}")

    print("\n=== Full 14-model roster, full budget ===")
    Xtr_full = train_pool[feats].astype(float).fillna(0.0).values
    ytr_full = train_pool[TARGET_COL].astype(float).values
    scaler_full = StandardScaler().fit(Xtr_full)
    full_roster_results = {}
    best_pred = None
    best_mae = np.inf
    best_name = None
    for mname, (model, needs_scaling) in full_regressor_roster().items():
        metrics, pred = fit_eval(model, needs_scaling, Xtr_full, ytr_full, Xte, yte, scaler_full, extended=True)
        full_roster_results[mname] = metrics
        print(f"  {mname:22s} MAE={metrics['MAE']:.4f} eV  R2={metrics['R2']:.3f}")
        if metrics["MAE"] < best_mae:
            best_mae, best_pred, best_name = metrics["MAE"], pred, mname

    print("\n=== Value of PBE information (full budget, RandomForest) ===")
    no_pbe_feats = [c for c in feats if c not in PBE_AUGMENTED_EXTRA_COLS]
    Xtr_nopbe = train_pool[no_pbe_feats].astype(float).fillna(0.0).values
    Xte_nopbe = test[no_pbe_feats].astype(float).fillna(0.0).values
    rf_model, _ = full_regressor_roster()["RandomForest"]
    rf_model.fit(Xtr_nopbe, ytr_full)
    pred_nopbe = rf_model.predict(Xte_nopbe)
    nopbe_metrics = {
        "MAE": float(mean_absolute_error(yte, pred_nopbe)),
        "RMSE": float(np.sqrt(mean_squared_error(yte, pred_nopbe))),
        "R2": float(r2_score(yte, pred_nopbe)),
    }
    print(f"  WITHOUT PBE features: MAE={nopbe_metrics['MAE']:.4f} eV  R2={nopbe_metrics['R2']:.3f}")
    print(f"  WITH    PBE features: MAE={full_roster_results['RandomForest']['MAE']:.4f} eV  "
          f"R2={full_roster_results['RandomForest']['R2']:.3f}")

    print(f"\n=== Open-shell vs closed-shell breakdown, best model = {best_name} ===")
    mask_open = test["is_open_shell_pbe"].astype(str).str.lower().isin(["true", "1"]).values
    openshell_breakdown = {}
    for label, mask in [("open_shell", mask_open), ("closed_shell", ~mask_open)]:
        yt, yp, pb = yte[mask], best_pred[mask], pbe_te[mask]
        openshell_breakdown[label] = {
            "n": int(mask.sum()),
            "ML_MAE": float(mean_absolute_error(yt, yp)),
            "naive_PBE_MAE": float(mean_absolute_error(yt, pb)),
        }
        print(f"  {label:12s} n={mask.sum():4d}  ML_MAE={openshell_breakdown[label]['ML_MAE']:.4f}  "
              f"naive_PBE_MAE={openshell_breakdown[label]['naive_PBE_MAE']:.4f}")

    out = {
        "naive_pbe_baseline": naive_metrics,
        "n_train_pool": n_pool, "n_test": len(test),
        "budget_curve": budget_results,
        "full_roster_full_budget": full_roster_results,
        "best_model_full_budget": best_name,
        "value_of_pbe_information": {
            "with_pbe_features_RandomForest": full_roster_results["RandomForest"],
            "without_pbe_features_RandomForest": nopbe_metrics,
        },
        "openshell_breakdown_best_model": openshell_breakdown,
    }
    out_path = PROCESSED / "phase4_transfer_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
