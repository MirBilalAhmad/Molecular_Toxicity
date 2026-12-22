#!/usr/bin/env python3
"""
STEP A - generate and cache the combined molecular representation.

Computed once, reused by every downstream model run. Writes one .npz per task to
data/features/.

Representation (the Step 6 winner, +0.018 ROC-AUC / +0.049 AUPR over the original
8 descriptors + ECFP4-1024):

    full RDKit descriptor block   ~217 raw columns, pruned per-split later
    ECFP4  (Morgan r=2)           2048 bits
    FCFP4  (feature-Morgan r=2)   2048 bits
    MACCS                          167 bits
    Avalon                        1024 bits
                                 -----
                                  5287 fingerprint bits + descriptors

Descriptors are stored RAW. Pruning, imputation and scaling must be fit on
training folds only, so that happens inside each split, not here.

Runs with no arguments.
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from featureset import fingerprint_block, descriptor_block

RDLogger.DisableLog("rdApp.*")
ap = argparse.ArgumentParser()
ap.add_argument("--clean-dir", default=str(HERE / "data/clean"))
ap.add_argument("--out-dir", default=str(HERE / "data/features"))
args, _ = ap.parse_known_args()

out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
files = sorted(p for p in Path(args.clean_dir).glob("*.csv") if "multitask" not in p.stem)
if not files:
    sys.exit(f"ERROR: no cleaned CSVs in {args.clean_dir}. Run build_clean_datasets.py first.")

for p in files:
    t0 = time.time()
    df = pd.read_csv(p)
    mols = [Chem.MolFromSmiles(s) for s in df.std_smiles]
    bad = [i for i, m in enumerate(mols) if m is None]
    if bad:
        df = df.drop(index=bad).reset_index(drop=True)
        mols = [m for m in mols if m is not None]
    FP = fingerprint_block(mols).astype(np.float32)
    D = descriptor_block(mols).astype(np.float32)
    np.savez_compressed(out / f"{p.stem}.npz",
                        fp=FP, desc=D.values, desc_cols=np.array(D.columns, dtype=object),
                        smiles=np.array(df.std_smiles, dtype=object),
                        scaffold=np.array(df.scaffold.fillna(""), dtype=object),
                        inchikey=np.array(df.inchikey, dtype=object),
                        labels=df[[c for c in df.columns if c not in
                                   ("inchikey","std_smiles","scaffold")]].values.astype(np.float32),
                        label_cols=np.array([c for c in df.columns if c not in
                                   ("inchikey","std_smiles","scaffold")], dtype=object))
    print(f"{p.stem:22s} {len(df):6d} mols  fp={FP.shape[1]}  desc={D.shape[1]}  "
          f"[{time.time()-t0:.0f}s]")
print(f"\nwrote {len(files)} feature files to {out}")
