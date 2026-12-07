import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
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
STRUCTURAL_COLS = ["natoms", "pld", "lcd", "density", "volume", "spacegroup_number"]
COMPOSITION_EXTRA_COLS = ["has_tm3d", "n_tm3d_species"]
ANCHOR_COLS = ["bandgap_pbe", "net_magmom_pbe"]

BUDGETS = [0, 20, 50, 100, 250, 500, 1000, 2000, 4000, "full"]
N_REPEATS = 5


def base_feature_cols(df):
    magpie = [c for c in df.columns if c.startswith("magpie_")]
    return magpie + STRUCTURAL_COLS + COMPOSITION_EXTRA_COLS + ANCHOR_COLS


def models_subset():
    return {
        "RandomForest": (RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), False),
        "LightGBM": (lgb.LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                        random_state=SEED, n_jobs=-1, verbosity=-1), False),
        "Ridge": (Ridge(alpha=1.0, random_state=SEED), True),
    }


def fit_eval(model, needs_scaling, Xtr, ytr, Xte, yte, scaler):
    X_fit = scaler.transform(Xtr) if needs_scaling else Xtr
    X_pred = scaler.transform(Xte) if needs_scaling else Xte
    model.fit(X_fit, ytr)
    pred = model.predict(X_pred)
    return float(mean_absolute_error(yte, pred))


def main():
    df = pd.read_csv(DATA_DIR / "qmof_multifidelity_features.csv", low_memory=False)
    df = df.dropna(subset=[TARGET_COL, SOURCE_COL, "bandgap_hle17", "bandgap_hse06_10hf"])
    base_feats = base_feature_cols(df)
    feats = base_feats + ["fidelity_index"]

    train_pool, test = train_test_split(df, test_size=0.2, random_state=SEED)
    Xte = test[base_feats].copy()
    Xte["fidelity_index"] = 3
    Xte = Xte.astype(float).fillna(0.0).values
    yte = test[TARGET_COL].astype(float).values

    aux_rows = []
    for fid_idx, target_col in [(1, "bandgap_hle17"), (2, "bandgap_hse06_10hf")]:
        sub = train_pool[base_feats + [target_col]].copy()
        sub["fidelity_index"] = fid_idx
        sub = sub.rename(columns={target_col: "_y"})
        aux_rows.append(sub)
    aux_df = pd.concat(aux_rows, ignore_index=True)
    Xaux = aux_df[feats].astype(float).fillna(0.0).values
    yaux = aux_df["_y"].astype(float).values
    print(f"Auxiliary mixed-fidelity source pool: {len(Xaux)} rows "
          f"(2 fidelities x {len(train_pool)} structures)")

    n_pool = len(train_pool)
    rng = np.random.RandomState(SEED)

    results = {"single_source": [], "mixed_source": []}

    for budget in BUDGETS:
        n_repeats = 1 if budget in (0, "full") else N_REPEATS
        n_sub = n_pool if budget == "full" else (0 if budget == 0 else min(budget, n_pool))
        for rep in range(n_repeats):
            if budget == "full":
                hse06_sample = train_pool
            elif budget == 0:
                hse06_sample = train_pool.iloc[0:0]
            else:
                idx = rng.choice(n_pool, size=n_sub, replace=False)
                hse06_sample = train_pool.iloc[idx]

            if len(hse06_sample) > 0:
                Xtr_single = hse06_sample[base_feats].astype(float).fillna(0.0).values
                ytr_single = hse06_sample[TARGET_COL].astype(float).values
                Xte_single = test[base_feats].astype(float).fillna(0.0).values
                scaler_s = StandardScaler().fit(Xtr_single)
                single_maes = {}
                for mname, (model, needs_scaling) in models_subset().items():
                    single_maes[mname] = fit_eval(model, needs_scaling, Xtr_single, ytr_single,
                                                   Xte_single, yte, scaler_s)
            else:
                pbe_te = test[SOURCE_COL].astype(float).values
                naive_mae = float(mean_absolute_error(yte, pbe_te))
                single_maes = {m: naive_mae for m in models_subset()}

            mixed_X_parts = [Xaux]
            mixed_y_parts = [yaux]
            if len(hse06_sample) > 0:
                Xhse = hse06_sample[base_feats].copy()
                Xhse["fidelity_index"] = 3
                mixed_X_parts.append(Xhse[feats].astype(float).fillna(0.0).values)
                mixed_y_parts.append(hse06_sample[TARGET_COL].astype(float).values)
            Xtr_mixed = np.vstack(mixed_X_parts)
            ytr_mixed = np.concatenate(mixed_y_parts)
            scaler_m = StandardScaler().fit(Xtr_mixed)
            mixed_maes = {}
            for mname, (model, needs_scaling) in models_subset().items():
                mixed_maes[mname] = fit_eval(model, needs_scaling, Xtr_mixed, ytr_mixed,
                                              Xte, yte, scaler_m)

            results["single_source"].append({"budget": budget, "n_hse06_labels": n_sub,
                                              "repeat": rep, "mae": single_maes})
            results["mixed_source"].append({"budget": budget, "n_hse06_labels": n_sub,
                                             "n_total_train": len(Xtr_mixed),
                                             "repeat": rep, "mae": mixed_maes})

        s_rf = np.mean([r["mae"]["RandomForest"] for r in results["single_source"] if r["budget"] == budget])
        m_rf = np.mean([r["mae"]["RandomForest"] for r in results["mixed_source"] if r["budget"] == budget])
        print(f"budget={budget!s:>6}  n_hse06={n_sub:5d}  "
              f"single-source RF MAE={s_rf:.4f}   mixed-source RF MAE={m_rf:.4f}   "
              f"mixed_better={m_rf < s_rf}")

    out_path = PROCESSED / "phase7_single_vs_mixed_source_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
