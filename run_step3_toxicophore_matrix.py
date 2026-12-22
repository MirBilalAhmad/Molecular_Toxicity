#!/usr/bin/env python3
"""
Cross-endpoint toxicophore matrix.

The single strongest piece of evidence that this interpretability protocol recovers
mechanism rather than a generic 'toxicity' signature: run the same structural-alert
enrichment across every Tox21 endpoint and show that each one recovers its OWN
pharmacology. The Michael-acceptor sign flip between NR-AhR (depleted, a planar
ligand-binding receptor) and SR-ARE (enriched, an electrophile sensor) is the
cleanest single demonstration.

No model is trained here -- enrichment is a property of the data, not the classifier,
so this is pure statistics and runs in seconds per endpoint.

Discovery is on the scaffold-split TRAINING portion; replication is tested on the
held-out scaffolds, so nothing in the figure is circular.
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import numpy as np, pandas as pd
from rdkit import RDLogger

from alerts import alert_matrix, n_fused_aromatic_rings
from enrichment import enrichment_table
from features import mols_from_smiles
from splits import random_scaffold_split

RDLogger.DisableLog("rdApp.*")

ap = argparse.ArgumentParser()
ap.add_argument("--clean-dir", default=str(HERE / "data/clean"))
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--min-support", type=int, default=10)
args, _unknown = ap.parse_known_args()

clean = Path(args.clean_dir)
files = sorted(p for p in clean.glob("*.csv"))
if not files:
    sys.exit(f"ERROR: no cleaned CSVs in {clean}. Run build_clean_datasets.py first.")

records = []
for path in files:
    df = pd.read_csv(path)
    labels = [c for c in df.columns
              if c not in {"inchikey", "std_smiles", "scaffold", "smiles", "mol_id"}]
    for lb in labels:
        sub = df[df[lb].notna()].reset_index(drop=True)
        if len(sub) < 500 or sub[lb].sum() < 30:
            continue
        name = path.stem if len(labels) == 1 else f"{path.stem}:{lb}"
        t0 = time.time()
        smi = sub.std_smiles.tolist()
        mols = mols_from_smiles(smi)
        y = sub[lb].values.astype(float)
        A, anames = alert_matrix(mols)
        fused = np.array([n_fused_aromatic_rings(m) for m in mols])
        A = np.column_stack([A, (fused >= 3).astype(np.uint8)])
        anames = anames + ["fused_aromatic_rings>=3"]

        per_seed = []
        for seed in range(args.seeds):
            tr, va, te = random_scaffold_split(smi, 0.8, 0.1, 0.1, seed=seed)
            fit = np.concatenate([tr, va])
            e_tr = enrichment_table(A[fit], y[fit], anames, min_support=args.min_support)
            e_te = enrichment_table(A[te], y[te], anames, min_support=3)
            m = e_tr[["feature", "support", "log2_or", "odds_ratio", "q_value"]].merge(
                e_te[["feature", "odds_ratio", "p_value"]].rename(
                    columns={"odds_ratio": "test_or", "p_value": "test_p"}),
                on="feature", how="left")
            m["seed"] = seed
            per_seed.append(m)
        agg = (pd.concat(per_seed).groupby("feature")
               .agg(support=("support", "mean"), log2_or=("log2_or", "mean"),
                    odds_ratio=("odds_ratio", "mean"), q_value=("q_value", "mean"),
                    test_or=("test_or", "mean"), test_p=("test_p", "mean"))
               .reset_index())
        agg["endpoint"] = name
        agg["n"] = len(sub)
        agg["actives"] = int(y.sum())
        agg["replicated"] = (agg.test_or > 1) & (agg.test_p < 0.05)
        records.append(agg)
        print(f"{name:22s} n={len(sub):5d} actives={int(y.sum()):4d}  "
              f"alerts tested={len(agg):2d}  significant={int((agg.q_value<0.05).sum()):2d}  "
              f"[{time.time()-t0:.0f}s]")

long = pd.concat(records, ignore_index=True)
long.to_csv(HERE / "results/toxicophore_matrix_long.csv", index=False)
wide = long.pivot(index="feature", columns="endpoint", values="log2_or")
sig  = long.pivot(index="feature", columns="endpoint", values="q_value")
wide.to_csv(HERE / "results/toxicophore_matrix_log2or.csv")
sig.to_csv(HERE / "results/toxicophore_matrix_qvalues.csv")
print(f"\nwrote results/toxicophore_matrix_*.csv   ({wide.shape[0]} alerts x {wide.shape[1]} endpoints)")
