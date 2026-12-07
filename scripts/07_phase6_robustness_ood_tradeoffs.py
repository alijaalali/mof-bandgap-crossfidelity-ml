import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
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
PBE_AUGMENTED_EXTRA_COLS = ["bandgap_pbe", "net_magmom_pbe"]

TM3D = ["Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"]


def pbe_augmented_features(df):
    magpie = [c for c in df.columns if c.startswith("magpie_")]
    return magpie + STRUCTURAL_COLS + COMPOSITION_EXTRA_COLS + PBE_AUGMENTED_EXTRA_COLS


def main():
    df = pd.read_csv(DATA_DIR / "qmof_multifidelity_features.csv", low_memory=False)
    df = df.dropna(subset=[TARGET_COL, SOURCE_COL])
    feats = pbe_augmented_features(df)

    phase1_tbl = pd.read_csv(DATA_DIR / "qmof_multifidelity.csv", low_memory=False,
                              usecols=["qmof_id", "tm3d_elements"])
    df = df.merge(phase1_tbl, on="qmof_id", how="left")

    train_pool, test = train_test_split(df, test_size=0.2, random_state=SEED)
    Xtr = train_pool[feats].astype(float).fillna(0.0).values
    ytr = train_pool[TARGET_COL].astype(float).values
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test[TARGET_COL].astype(float).values
    pbe_te = test[SOURCE_COL].astype(float).values
    mask_open = test["is_open_shell_pbe"].astype(str).str.lower().isin(["true", "1"]).values

    et_main = ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    pred_main = et_main.predict(Xte)

    print("=== F: leave-one-metal-out, PBE->HSE06 transfer task ===")
    df["tm3d_list"] = df["tm3d_elements"].fillna("").apply(lambda s: s.split(",") if s else [])
    lomo_results = []
    for metal in TM3D:
        held_mask = df["tm3d_list"].apply(lambda lst: metal in lst)
        n_held = held_mask.sum()
        if n_held < 15:
            continue
        held = df[held_mask]
        rest = df[~held_mask]
        Xtr_lomo = rest[feats].astype(float).fillna(0.0).values
        ytr_lomo = rest[TARGET_COL].astype(float).values
        Xheld = held[feats].astype(float).fillna(0.0).values
        yheld = held[TARGET_COL].astype(float).values
        pbe_held = held[SOURCE_COL].astype(float).values
        m = ExtraTreesRegressor(n_estimators=200, random_state=SEED, n_jobs=-1).fit(Xtr_lomo, ytr_lomo)
        pred_held = m.predict(Xheld)
        lomo_results.append({
            "held_out_metal": metal, "n_held": int(n_held),
            "ML_MAE": float(mean_absolute_error(yheld, pred_held)),
            "naive_PBE_MAE": float(mean_absolute_error(yheld, pbe_held)),
        })
    for r in sorted(lomo_results, key=lambda x: -x["ML_MAE"]):
        print(f"  held-out {r['held_out_metal']:3s} (n={r['n_held']:4d})  "
              f"ML_MAE={r['ML_MAE']:.4f}  naive_PBE_MAE={r['naive_PBE_MAE']:.4f}")
    in_dist_mae = float(mean_absolute_error(yte, pred_main))
    lomo_mean_mae = float(np.mean([r["ML_MAE"] for r in lomo_results])) if lomo_results else None
    print(f"  in-distribution (Phase 4) MAE={in_dist_mae:.4f}  vs.  LOMO pooled mean MAE={lomo_mean_mae:.4f}")

    print("\n=== G: robustness to PBE input noise ===")
    j_pbe = feats.index("bandgap_pbe")
    rng = np.random.RandomState(SEED)
    noise_results = []
    for sigma in [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]:
        Xte_noisy = Xte.copy()
        Xte_noisy[:, j_pbe] = Xte_noisy[:, j_pbe] + rng.normal(0, sigma, size=Xte.shape[0])
        pred_noisy = et_main.predict(Xte_noisy)
        mae = float(mean_absolute_error(yte, pred_noisy))
        noise_results.append({"noise_sigma_eV": sigma, "MAE": mae})
        print(f"  PBE input noise sigma={sigma:.2f} eV -> MAE={mae:.4f} eV")

    print("\n=== H: duplicate-composition leakage audit ===")
    train_formulas = set(train_pool["formula_reduced"])
    test_dup_mask = test["formula_reduced"].isin(train_formulas).values
    n_dup = int(test_dup_mask.sum())
    print(f"  {n_dup}/{len(test)} ({n_dup/len(test):.1%}) test structures share a reduced formula "
          f"with a training structure (different polymorph/topology, same composition).")
    mae_with_dup = float(mean_absolute_error(yte, pred_main))
    if (~test_dup_mask).sum() > 0:
        mae_dedup = float(mean_absolute_error(yte[~test_dup_mask], pred_main[~test_dup_mask]))
    else:
        mae_dedup = None
    print(f"  Full test MAE={mae_with_dup:.4f}  vs.  composition-deduplicated-test MAE={mae_dedup}")
    assert len(set(train_pool["qmof_id"]) & set(test["qmof_id"])) == 0, "exact structure overlap between train/test!"
    print("  Confirmed: zero exact qmof_id overlap between train and test (no literal row duplication).")

    print("\n=== I: subgroup slices -- source database, synthesized vs hypothetical ===")
    slice_results = {}
    for col in ["source", "synthesized"]:
        sub_out = []
        for val, sub_mask in test.groupby(col).groups.items():
            idx = test.index.get_indexer(sub_mask)
            n = len(idx)
            if n < 10:
                continue
            sub_out.append({
                str(val): {"n": int(n), "MAE": float(mean_absolute_error(yte[idx], pred_main[idx])),
                           "naive_PBE_MAE": float(mean_absolute_error(yte[idx], pbe_te[idx]))}
            })
        slice_results[col] = sub_out
        print(f"  by {col}:")
        for row in sub_out:
            for k, v in row.items():
                print(f"    {k:12s} n={v['n']:5d}  ML_MAE={v['MAE']:.4f}  naive_PBE_MAE={v['naive_PBE_MAE']:.4f}")

    print("\n=== J: worst-case inspection, top 15 highest-error test structures ===")
    abs_err = np.abs(pred_main - yte)
    worst_idx = np.argsort(-abs_err)[:15]
    worst_rows = []
    for i in worst_idx:
        row = test.iloc[i]
        worst_rows.append({
            "qmof_id": row["qmof_id"], "formula": row["formula_reduced"],
            "is_open_shell": bool(mask_open[i]), "source": row["source"],
            "true_HSE06": float(yte[i]), "pred_HSE06": float(pred_main[i]),
            "PBE": float(pbe_te[i]), "abs_error": float(abs_err[i]),
        })
        print(f"  {row['qmof_id']:14s} {row['formula_reduced']:20s} open_shell={mask_open[i]!s:5s} "
              f"true={yte[i]:.3f} pred={pred_main[i]:.3f} PBE={pbe_te[i]:.3f} |err|={abs_err[i]:.3f}")
    frac_open_in_worst15 = float(np.mean([r["is_open_shell"] for r in worst_rows]))
    print(f"  Fraction of worst-15 that are open-shell: {frac_open_in_worst15:.2f} "
          f"(test-set base rate: {mask_open.mean():.3f})")

    print("\n=== K: bias-variance decomposition (25 bootstrap RandomForest refits) ===")
    n_boot = 25
    rng2 = np.random.RandomState(SEED)
    boot_preds = np.zeros((n_boot, len(yte)))
    for b in range(n_boot):
        idx = rng2.choice(len(Xtr), size=len(Xtr), replace=True)
        m = RandomForestRegressor(n_estimators=150, random_state=SEED + b, n_jobs=-1)
        m.fit(Xtr[idx], ytr[idx])
        boot_preds[b] = m.predict(Xte)
    mean_pred = boot_preds.mean(axis=0)
    bias = mean_pred - yte
    variance_per_point = boot_preds.var(axis=0)
    mean_bias_sq = float((bias ** 2).mean())
    mean_variance = float(variance_per_point.mean())
    mse_total = float(np.mean((boot_preds - yte[None, :]) ** 2))
    irreducible = mse_total - mean_bias_sq - mean_variance
    print(f"  mean(bias^2)={mean_bias_sq:.4f}  mean(variance)={mean_variance:.4f}  "
          f"total MSE={mse_total:.4f}  irreducible remainder={irreducible:.4f}")
    bias_open = float((bias[mask_open] ** 2).mean())
    var_open = float(variance_per_point[mask_open].mean())
    bias_closed = float((bias[~mask_open] ** 2).mean())
    var_closed = float(variance_per_point[~mask_open].mean())
    print(f"  open-shell:   bias^2={bias_open:.4f}  variance={var_open:.4f}")
    print(f"  closed-shell: bias^2={bias_closed:.4f}  variance={var_closed:.4f}")

    print("\n=== L: Pareto frontier, accuracy vs. training cost (Phase 4 full roster) ===")
    phase4_path = PROCESSED / "phase4_transfer_results.json"
    pareto = None
    if phase4_path.exists():
        with open(phase4_path) as f:
            phase4 = json.load(f)
        roster = phase4["full_roster_full_budget"]
        points = [{"model": k, "MAE": v["MAE"], "train_seconds": v["train_seconds"]} for k, v in roster.items()]
        points.sort(key=lambda p: p["train_seconds"])
        pareto_front = []
        best_mae_so_far = np.inf
        for p in points:
            if p["MAE"] < best_mae_so_far:
                pareto_front.append(p)
                best_mae_so_far = p["MAE"]
        pareto = {"all_points": points, "pareto_front": pareto_front}
        print("  Pareto-efficient models (lowest MAE for their training-time budget):")
        for p in pareto_front:
            print(f"    {p['model']:22s} MAE={p['MAE']:.4f}  train_seconds={p['train_seconds']:.2f}")
    else:
        print("  Phase 4 results file not found -- skipped.")

    print("\n=== M: training-time scaling vs. dataset size ===")
    scaling = []
    for n_sub in [500, 1000, 2000, 4000, len(Xtr)]:
        n_sub = min(n_sub, len(Xtr))
        idx = rng.choice(len(Xtr), size=n_sub, replace=False)
        for name, model in [
            ("RandomForest", RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)),
            ("LightGBM", lgb.LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                            random_state=SEED, n_jobs=-1, verbosity=-1)),
        ]:
            t0 = time.time()
            model.fit(Xtr[idx], ytr[idx])
            elapsed = time.time() - t0
            scaling.append({"model": name, "n_train": n_sub, "train_seconds": round(elapsed, 3)})
    for row in scaling:
        print(f"  {row['model']:12s} n_train={row['n_train']:5d}  train_seconds={row['train_seconds']:.3f}")

    out = {
        "lomo_transfer": lomo_results,
        "in_distribution_vs_lomo": {"in_distribution_MAE": in_dist_mae, "lomo_pooled_mean_MAE": lomo_mean_mae},
        "noise_robustness": noise_results,
        "leakage_audit": {
            "n_test": len(test), "n_duplicate_composition": n_dup,
            "frac_duplicate_composition": n_dup / len(test),
            "mae_with_duplicates": mae_with_dup, "mae_composition_deduplicated": mae_dedup,
            "exact_qmof_id_overlap": 0,
        },
        "subgroup_slices": slice_results,
        "worst_case_15": worst_rows,
        "worst_case_open_shell_fraction": frac_open_in_worst15,
        "bias_variance": {
            "mean_bias_sq": mean_bias_sq, "mean_variance": mean_variance,
            "mse_total": mse_total, "irreducible_remainder": irreducible,
            "open_shell": {"bias_sq": bias_open, "variance": var_open},
            "closed_shell": {"bias_sq": bias_closed, "variance": var_closed},
        },
        "pareto_frontier": pareto,
        "computational_scaling": scaling,
    }
    out_path = PROCESSED / "phase6b_robustness_ood_tradeoffs_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
