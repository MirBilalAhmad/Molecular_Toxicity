#!/usr/bin/env python3
"""
STEP 1 OF THE REVISION: build the clean, deduplicated, standardized datasets.

Everything downstream (scaffold splits, conformal prediction, external validation)
depends on this, so it runs first and exactly once. Writes:

    data/clean/<task>.csv            standardized, deduplicated, with scaffold column
    results/standardization_report.csv   <- paste straight into the Methods section

Label-conflict policy is "drop": when the same standardized structure carries
disagreeing labels, that record's label is set to NaN and the record is removed,
rather than silently keeping one arbitrary copy.
"""
import argparse, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import pandas as pd
from standardize import standardize_dataset
from splits import murcko_scaffold
from paths import find_data_root

ap = argparse.ArgumentParser(description="Build clean, deduplicated datasets.")
# Defaults to <this script's folder>/data so it runs with NO arguments --
# in Spyder you can just press Run, or use %runfile ... --wdir
ap.add_argument("--src", default=None,
                help="Folder containing Tox21/ and Clintox/. "
                     "Leave unset and it will be found automatically.")
ap.add_argument("--out", default=str(HERE / "data/clean"))
ap.add_argument("--conflict-policy", default="drop", choices=["drop", "majority"])
args, _unknown = ap.parse_known_args()

SRC = find_data_root(HERE, args.src, needs='Tox21')
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
(HERE / "results").mkdir(exist_ok=True)

print(f"[paths] script  : {HERE}")
print(f"[paths] --src   : {SRC}")
print(f"[paths] --out   : {OUT}")

tox_dir = SRC / "Tox21"
jobs = [(q, ["label"]) for q in sorted(tox_dir.glob("*.csv"))]
clintox = next(iter(sorted(SRC.glob("[Cc]lin[Tt]ox/*.csv"))), SRC/"Clintox/clintox.csv")
if clintox.exists():
    jobs.append((clintox, ["FDA_APPROVED", "CT_TOX"]))

rows = []
for path, labels in jobs:
    t0 = time.time()
    raw = pd.read_csv(path)
    clean, rep = standardize_dataset(raw, "smiles", labels,
                                     conflict_policy=args.conflict_policy)
    clean = clean.dropna(subset=labels, how="all").reset_index(drop=True)
    clean["scaffold"] = [murcko_scaffold(s) for s in clean["std_smiles"]]

    name = path.stem
    clean.to_csv(OUT / f"{name}.csv", index=False)
    d = rep.as_dict()
    d["task"] = name
    d["n_final"] = len(clean)
    d["n_unique_scaffolds"] = clean["scaffold"].nunique()
    for lb in labels:
        if lb in clean:
            d[f"n_active_{lb}"] = int((clean[lb] == 1).sum())
            d[f"n_inactive_{lb}"] = int((clean[lb] == 0).sum())
    rows.append(d)
    print(f"{name:16s} {rep.n_input:6d} -> {len(clean):6d}  "
          f"(dup {rep.n_duplicate_rows:5d}, conflicts {rep.n_label_conflicts:4d}, "
          f"rejected {sum(rep.rejections.values()):4d})  "
          f"scaffolds={clean['scaffold'].nunique():5d}  [{time.time()-t0:.0f}s]")

rep_df = pd.DataFrame(rows)
front = ["task", "n_input", "n_kept", "n_final", "n_duplicate_rows",
         "n_label_conflicts", "n_unique_scaffolds"]
rep_df = rep_df[front + [c for c in rep_df.columns if c not in front]]
rep_df.to_csv(HERE / "results/standardization_report.csv", index=False)
print(f"\nwrote {len(jobs)} clean files to {OUT} and results/standardization_report.csv")
