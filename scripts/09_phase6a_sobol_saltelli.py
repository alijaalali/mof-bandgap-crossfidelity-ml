import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze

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

    et = ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)

    magpie3 = [f for f in feats if f.startswith("magpie_")][:3]
    key_feats = ["bandgap_pbe", "net_magmom_pbe", "natoms", "pld", "lcd", "density"] + magpie3
    key_idx = [feats.index(f) for f in key_feats]

    background = np.median(Xtr, axis=0)

    X_all = np.vstack([Xtr, Xte])
    bounds = []
    for j in key_idx:
        lo, hi = np.percentile(X_all[:, j], [1, 99])
        if hi <= lo:
            hi = lo + 1e-6
        bounds.append([float(lo), float(hi)])

    problem = {
        "num_vars": len(key_feats),
        "names": key_feats,
        "bounds": bounds,
    }

    N = 4096
    param_values = sobol_sample.sample(problem, N, calc_second_order=True, seed=SEED)
    n_eval = param_values.shape[0]
    print(f"Saltelli design: {n_eval} total model evaluations for D={len(key_feats)} varied features")

    X_design = np.tile(background, (n_eval, 1))
    for col_pos, j in enumerate(key_idx):
        X_design[:, j] = param_values[:, col_pos]

    Y = et.predict(X_design)

    Si = sobol_analyze.analyze(problem, Y, calc_second_order=True, print_to_console=True, seed=SEED)

    s1 = {f: float(v) for f, v in zip(key_feats, Si["S1"])}
    s1_conf = {f: float(v) for f, v in zip(key_feats, Si["S1_conf"])}
    st = {f: float(v) for f, v in zip(key_feats, Si["ST"])}
    st_conf = {f: float(v) for f, v in zip(key_feats, Si["ST_conf"])}

    s2 = {}
    s2_conf = {}
    for i in range(len(key_feats)):
        for jx in range(i + 1, len(key_feats)):
            pair = f"{key_feats[i]}__{key_feats[jx]}"
            s2[pair] = float(Si["S2"][i, jx])
            s2_conf[pair] = float(Si["S2_conf"][i, jx])

    out = {
        "method": "Saltelli-sampled Sobol (SALib sobol sampler/analyzer), "
                  "N=4096 base samples, calc_second_order=True",
        "n_evaluations": int(n_eval),
        "varied_features": key_feats,
        "bounds_1st_99th_percentile": {f: b for f, b in zip(key_feats, bounds)},
        "background_held_at_training_median": True,
        "S1_first_order": s1,
        "S1_conf": s1_conf,
        "ST_total_order": st,
        "ST_conf": st_conf,
        "S2_second_order_interactions": s2,
        "S2_conf": s2_conf,
    }
    out_path = PROCESSED / "phase6a_sobol_saltelli_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")

    print("\nSummary -- First-order S1 (sorted):")
    for f, v in sorted(s1.items(), key=lambda kv: -kv[1]):
        print(f"  {f:28s} S1={v:.4f} (+/-{s1_conf[f]:.4f})  ST={st[f]:.4f} (+/-{st_conf[f]:.4f})")


if __name__ == "__main__":
    main()
