#!/usr/bin/env python3
"""
Merge the 12 cleaned Tox21 endpoint files into one multitask matrix.

Single-task models see only the compounds measured on their own endpoint
(max 6,238). The union across endpoints is 7,544 compounds, and a masked
multitask model trains on all of them -- learning a shared molecular
representation from every available measurement. That is the structural
advantage the MoleculeNet deep-learning baselines have and the original
manuscript's single-task tree ensembles do not.

Writes data/clean/tox21_multitask.csv: inchikey, std_smiles, scaffold,
then one column per endpoint with NaN where unmeasured.
"""
from __future__ import annotations
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import pandas as pd

files = sorted(p for p in (HERE / "data/clean").glob("*.csv")
               if "clintox" not in p.stem and "multitask" not in p.stem)
if not files:
    sys.exit("ERROR: no cleaned Tox21 files. Run build_clean_datasets.py first.")

merged = None
for p in files:
    d = pd.read_csv(p)[["inchikey", "std_smiles", "scaffold", "label"]]
    d = d.rename(columns={"label": p.stem})
    merged = d if merged is None else merged.merge(
        d, on=["inchikey", "std_smiles", "scaffold"], how="outer")

tasks = [p.stem for p in files]
merged = merged.dropna(subset=["std_smiles"]).reset_index(drop=True)
out = HERE / "data/clean/tox21_multitask.csv"
merged.to_csv(out, index=False)

n = len(merged)
print(f"compounds (union)      : {n}")
print(f"endpoints              : {len(tasks)}")
print(f"label density          : {merged[tasks].notna().mean().mean()*100:.1f}%")
print(f"measured on all 12     : {int(merged[tasks].notna().all(axis=1).sum())}")
print(f"unique scaffolds       : {merged.scaffold.nunique()}")
print(f"\n{'endpoint':16s} {'measured':>9s} {'actives':>8s} {'% pos':>7s}  {'vs single-task':>14s}")
for t in tasks:
    m = merged[t].notna().sum(); a = int(merged[t].sum())
    single = len(pd.read_csv(HERE / f"data/clean/{t}.csv"))
    print(f"{t:16s} {m:9d} {a:8d} {100*a/m:6.1f}%  {n-single:+14d}")
print(f"\nwrote {out}")
