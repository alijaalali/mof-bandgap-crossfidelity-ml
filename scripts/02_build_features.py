from pathlib import Path

import numpy as np
import pandas as pd
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"

IN_FULL = DATA_DIR / "qmof_full_pbe.csv"
IN_MULTI = DATA_DIR / "qmof_multifidelity.csv"
OUT_FULL = DATA_DIR / "qmof_full_pbe_features.csv"
OUT_MULTI = DATA_DIR / "qmof_multifidelity_features.csv"

STRUCTURAL_COLS = ["natoms", "pld", "lcd", "density", "volume", "spacegroup_number"]
CLASSIFICATION_COLS = ["has_tm3d", "n_tm3d_species", "is_open_shell_pbe"]

featurizer = ElementProperty.from_preset("magpie")
FEATURE_NAMES = featurizer.feature_labels()


def composition_features(formula_reduced: str):
    try:
        comp = Composition(formula_reduced)
        feats = featurizer.featurize(comp)
        return feats
    except Exception:
        return [np.nan] * len(FEATURE_NAMES)


def build(in_path: Path, out_path: Path, extra_cols):
    df = pd.read_csv(in_path, low_memory=False)
    print(f"Loaded {in_path.name}: {len(df)} rows")

    feat_rows = [composition_features(f) for f in df["formula_reduced"]]
    feat_df = pd.DataFrame(feat_rows, columns=[f"magpie_{n}" for n in FEATURE_NAMES])

    n_failed = feat_df.isna().all(axis=1).sum()
    print(f"  composition featurization failed for {n_failed}/{len(df)} rows")

    keep_cols = ["qmof_id", "formula_reduced", "source", "synthesized"] + STRUCTURAL_COLS + CLASSIFICATION_COLS + extra_cols
    keep_cols = [c for c in keep_cols if c in df.columns]
    out_df = pd.concat([df[keep_cols].reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)

    before = len(out_df)
    out_df = out_df.dropna(subset=[f"magpie_{FEATURE_NAMES[0]}"])
    after = len(out_df)
    if before != after:
        print(f"  dropped {before - after} rows with failed featurization")

    out_df.to_csv(out_path, index=False)
    print(f"  wrote {out_path} : {len(out_df)} rows, {out_df.shape[1]} columns "
          f"({len(FEATURE_NAMES)} Magpie + {len(STRUCTURAL_COLS)} structural + "
          f"{len(CLASSIFICATION_COLS)} classification + {len(extra_cols)} target/extra)")
    return out_df


def main():
    build(IN_FULL, OUT_FULL, extra_cols=["bandgap_pbe", "directgap_pbe"])

    multi_extra = []
    for fid in ["pbe", "hle17", "hse06_10hf", "hse06"]:
        multi_extra += [f"bandgap_{fid}", f"net_magmom_{fid}", f"directgap_{fid}"]
    build(IN_MULTI, OUT_MULTI, extra_cols=multi_extra)


if __name__ == "__main__":
    main()
