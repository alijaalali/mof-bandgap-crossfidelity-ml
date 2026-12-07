import csv
import json
import re
from pathlib import Path

import pandas as pd
from pymatgen.core.periodic_table import Element

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
QMOF_CSV = DATA_DIR / "qmof_database" / "qmof_database" / "qmof.csv"

OUT_FULL = DATA_DIR / "qmof_full_pbe.csv"
OUT_MULTI = DATA_DIR / "qmof_multifidelity.csv"

FIDELITIES = ["pbe", "hle17", "hse06_10hf", "hse06"]
FIDELITY_LABELS = {
    "pbe": "PBE",
    "hle17": "HLE17",
    "hse06_10hf": "HSE06*",
    "hse06": "HSE06",
}

TM_3D = {"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"}

ELEMENT_TOKEN_RE = re.compile(r"[A-Z][a-z]?")


def formula_elements(formula_reduced: str) -> set:
    """Pull the element symbols out of a reduced formula string."""
    elements = set()
    for token in ELEMENT_TOKEN_RE.findall(formula_reduced):
        try:
            Element(token)
            elements.add(token)
        except ValueError:
            continue
    return elements


def classify_row(elements: set, net_magmom_pbe) -> dict:
    tm3d_present = sorted(elements & TM_3D)
    has_tm3d = len(tm3d_present) > 0
    try:
        magmom = float(net_magmom_pbe)
    except (TypeError, ValueError):
        magmom = None
    is_open_shell = (magmom is not None) and (magmom > 1e-3)
    return {
        "tm3d_elements": ",".join(tm3d_present),
        "has_tm3d": has_tm3d,
        "n_tm3d_species": len(tm3d_present),
        "net_magmom_pbe": magmom,
        "is_open_shell_pbe": is_open_shell,
    }


def main():
    rows_full = []
    rows_multi = []

    with open(QMOF_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            elements = formula_elements(row["info.formula_reduced"])

            base = {
                "qmof_id": row["qmof_id"],
                "formula": row["info.formula"],
                "formula_reduced": row["info.formula_reduced"],
                "source": row["info.source"],
                "synthesized": row["info.synthesized"],
                "natoms": row["info.natoms"],
                "pld": row["info.pld"],
                "lcd": row["info.lcd"],
                "density": row["info.density"],
                "volume": row["info.volume"],
                "spacegroup_number": row["info.symmetry.spacegroup_number"],
            }
            cls = classify_row(elements, row["outputs.pbe.net_magmom"])
            base.update(cls)

            gaps = {}
            present = {}
            for fid in FIDELITIES:
                gap = row[f"outputs.{fid}.bandgap"]
                magmom = row[f"outputs.{fid}.net_magmom"]
                direct = row[f"outputs.{fid}.directgap"]
                gaps[f"bandgap_{fid}"] = gap if gap != "" else None
                gaps[f"net_magmom_{fid}"] = magmom if magmom != "" else None
                gaps[f"directgap_{fid}"] = direct if direct != "" else None
                present[fid] = gap != ""

            full_row = dict(base)
            full_row["bandgap_pbe"] = gaps["bandgap_pbe"]
            full_row["net_magmom_pbe_out"] = gaps["net_magmom_pbe"]
            full_row["directgap_pbe"] = gaps["directgap_pbe"]
            rows_full.append(full_row)

            if all(present.values()):
                multi_row = dict(base)
                multi_row.update(gaps)
                rows_multi.append(multi_row)

    df_full = pd.DataFrame(rows_full)
    df_multi = pd.DataFrame(rows_multi)

    df_full.to_csv(OUT_FULL, index=False)
    df_multi.to_csv(OUT_MULTI, index=False)

    print(f"Full PBE table: {len(df_full)} rows -> {OUT_FULL}")
    print(f"Four-fidelity table: {len(df_multi)} rows -> {OUT_MULTI}")
    print()
    print("Four-fidelity subset, open-shell 3d-TM breakdown:")
    print(df_multi["has_tm3d"].value_counts())
    print()
    print("Of the four-fidelity subset, PBE net |magmom| > 0 (open-shell) by TM-3d presence:")
    print(df_multi.groupby("has_tm3d")["net_magmom_pbe"].apply(lambda s: (s.astype(float) > 1e-3).mean()))
    print()
    for fid in FIDELITIES:
        col = f"bandgap_{fid}"
        vals = pd.to_numeric(df_multi[col], errors="coerce")
        print(f"{FIDELITY_LABELS[fid]:7s} bandgap (four-fidelity subset): "
              f"mean={vals.mean():.3f} eV, median={vals.median():.3f} eV, n={vals.notna().sum()}")


if __name__ == "__main__":
    main()
