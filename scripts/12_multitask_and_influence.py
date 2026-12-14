import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
SEED = 42

df = pd.read_csv(BASE / "data/qmof_multifidelity_features.csv", low_memory=False)

STRUCTURAL_COLS = ["natoms", "pld", "lcd", "density", "volume", "spacegroup_number"]
COMPOSITION_EXTRA_COLS = ["has_tm3d", "n_tm3d_species"]
PBE_AUGMENTED_EXTRA_COLS = ["bandgap_pbe", "net_magmom_pbe"]
magpie = [c for c in df.columns if c.startswith("magpie_")]
feats = magpie + STRUCTURAL_COLS + COMPOSITION_EXTRA_COLS + PBE_AUGMENTED_EXTRA_COLS

TARGETS = ["bandgap_hle17", "bandgap_hse06_10hf", "bandgap_hse06"]
df = df.dropna(subset=TARGETS + ["bandgap_pbe"])

X_all = df[feats].astype(float).fillna(0.0).values
Y_all = df[TARGETS].astype(float).values

print(f"Rows with all fidelities present: {len(df)}")

# ---------------------------------------------------------------------------
# 1. Multi-task joint-fidelity-prediction ablation
# ---------------------------------------------------------------------------

def run_multitask_trial(seed):
    idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.2, random_state=seed)
    Xtr, Xte = X_all[idx_train], X_all[idx_test]
    Ytr, Yte = Y_all[idx_train], Y_all[idx_test]

    single_task_mae = {}
    for j, tname in enumerate(TARGETS):
        m = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=8)
        m.fit(Xtr, Ytr[:, j])
        single_task_mae[tname] = mean_absolute_error(Yte[:, j], m.predict(Xte))

    mt_model = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=8)
    mt_model.fit(Xtr, Ytr)
    pred_mt = mt_model.predict(Xte)
    multi_task_mae = {tname: mean_absolute_error(Yte[:, j], pred_mt[:, j])
                       for j, tname in enumerate(TARGETS)}

    return single_task_mae, multi_task_mae


trials = [run_multitask_trial(seed) for seed in range(20)]
mt_summary = {}
for tname in TARGETS:
    st_vals = [t[0][tname] for t in trials]
    mt_vals = [t[1][tname] for t in trials]
    mt_summary[tname] = dict(
        single_task_mae_mean=float(np.mean(st_vals)), single_task_mae_std=float(np.std(st_vals)),
        multi_task_mae_mean=float(np.mean(mt_vals)), multi_task_mae_std=float(np.std(mt_vals)),
    )

print("\nMulti-task vs single-task MAE (20 seeds, mean +/- sd), eV:")
for tname, v in mt_summary.items():
    print(f"  {tname}: single={v['single_task_mae_mean']:.4f}+/-{v['single_task_mae_std']:.4f}  "
          f"multi={v['multi_task_mae_mean']:.4f}+/-{v['multi_task_mae_std']:.4f}")

# ---------------------------------------------------------------------------
# 2. Training-data leverage/influence cleaning (main bandgap_hse06 task)
# ---------------------------------------------------------------------------

y_hse06 = df["bandgap_hse06"].astype(float).values
mask_open = df["is_open_shell_pbe"].astype(str).str.lower().isin(["true", "1"]).values

pca = PCA(n_components=10, random_state=SEED)
Z = pca.fit_transform(X_all)
lin = LinearRegression().fit(Z, y_hse06)
resid = y_hse06 - lin.predict(Z)
n, p = Z.shape[0], Z.shape[1] + 1
Zd = np.column_stack([np.ones(n), Z])
XtX_inv = np.linalg.pinv(Zd.T @ Zd)
h = np.einsum("ij,jk,ik->i", Zd, XtX_inv, Zd)  # diag(H) without forming the n x n H matrix
h = np.clip(h, 1e-12, 1 - 1e-12)
mse = np.sum(resid ** 2) / (n - p)
cooks_d = (resid ** 2 / (p * mse)) * (h / (1 - h) ** 2)

n_flag = max(1, int(np.ceil(0.01 * n)))
flagged_idx = np.argsort(cooks_d)[::-1][:n_flag]
flagged_set = set(flagged_idx.tolist())
n_flagged_open = int(mask_open[flagged_idx].sum())

idx_train, idx_test, Xtr, Xte, ytr, yte = train_test_split(
    np.arange(n), X_all, y_hse06, test_size=0.2, random_state=SEED)
mask_open_test = mask_open[idx_test]

model_with = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=8)
model_with.fit(Xtr, ytr)
pred_with = model_with.predict(Xte)
mae_open_with = mean_absolute_error(yte[mask_open_test], pred_with[mask_open_test])
mae_closed_with = mean_absolute_error(yte[~mask_open_test], pred_with[~mask_open_test])

keep_mask = np.array([i not in flagged_set for i in idx_train])
n_removed = (~keep_mask).sum()
model_without = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=8)
model_without.fit(Xtr[keep_mask], ytr[keep_mask])
pred_without = model_without.predict(Xte)
mae_open_without = mean_absolute_error(yte[mask_open_test], pred_without[mask_open_test])
mae_closed_without = mean_absolute_error(yte[~mask_open_test], pred_without[~mask_open_test])

influence_summary = dict(
    n_total=int(n), n_flagged_top1pct=int(n_flag),
    n_flagged_open_shell=n_flagged_open, n_flagged_closed_shell=int(n_flag - n_flagged_open),
    n_removed_from_training_fold=int(n_removed),
    mae_open_with_flagged=float(mae_open_with), mae_closed_with_flagged=float(mae_closed_with),
    mae_open_without_flagged=float(mae_open_without), mae_closed_without_flagged=float(mae_closed_without),
)
print("\nInfluence-cleaning result (bandgap_hse06):")
for k, v in influence_summary.items():
    print(f"  {k}: {v}")

out = dict(multitask_ablation=mt_summary, influence_cleaning=influence_summary)
out_path = BASE / "data/processed/multitask_and_influence_results.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nWritten: {out_path}")
