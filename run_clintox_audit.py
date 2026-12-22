#!/usr/bin/env python3
"""
ClinTox protocol audit. Runs with NO arguments - press Run in Spyder.

ClinTox needs its own script for two reasons: it lives in a Clintox/ folder
rather than Tox21/, and it carries two label columns (FDA_APPROVED, CT_TOX)
instead of a single 'label'. Both tasks are audited in one go.

Uses 25 seeds rather than 5: with ~100 minority-class compounds, scaffold-split
estimates are very noisy and 5 seeds will not pin them down.
"""
from __future__ import annotations
import sys, time, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

from standardize import standardize_dataset
from splits import random_scaffold_split, split_diagnostics, check_split

RDLogger.DisableLog("rdApp.*")
GEN = GetMorganGenerator(radius=2, fpSize=1024)
DESC = [Descriptors.MolWt, Descriptors.NumValenceElectrons, Descriptors.MolLogP,
        Descriptors.TPSA, Descriptors.NumHDonors, Descriptors.NumHAcceptors,
        Descriptors.NumRotatableBonds, Descriptors.RingCount]
N_SEEDS = 25


def find_clintox() -> Path:
    for pat in ("**/[Cc]lin[Tt]ox/*.csv", "**/clintox.csv"):
        hits = [p for p in HERE.glob(pat) if "clean" not in p.parts]
        if hits:
            return sorted(hits)[0]
    sys.exit(f"ERROR: could not find a raw clintox.csv under {HERE}")


def featurize(smiles):
    X, keep = [], []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        try:
            d = [float(f(m)) for f in DESC]
        except Exception:
            continue
        X.append(np.concatenate([d, np.array(GEN.GetFingerprint(m), dtype=float)]))
        keep.append(i)
    return np.asarray(X), np.asarray(keep)


def model(seed):
    return LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=48,
                          min_child_samples=20, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.6, random_state=seed, n_jobs=2, verbose=-1)


path = find_clintox()
print(f"[paths] ClinTox: {path}")
raw_all = pd.read_csv(path)
results = {}

for task in ["FDA_APPROVED", "CT_TOX"]:
    if task not in raw_all.columns:
        print(f"  (no column {task}, skipping)"); continue
    t0 = time.time()
    raw = raw_all[["smiles", task]].rename(columns={task: "label"})
    raw = raw[raw.label.notna()].reset_index(drop=True)

    # A: original protocol
    Xa, keep = featurize(raw.smiles.tolist()); ya = raw.label.values[keep].astype(float)
    aucs, auprs = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=92).split(Xa, ya):
        m = model(92).fit(Xa[tr], ya[tr]); p = m.predict_proba(Xa[te])[:, 1]
        aucs.append(roc_auc_score(ya[te], p)); auprs.append(average_precision_score(ya[te], p))
    A = (np.mean(aucs), np.std(aucs), np.mean(auprs), np.std(auprs), len(ya))

    df, rep = standardize_dataset(raw, "smiles", ["label"])
    df = df[df.label.notna()].reset_index(drop=True)
    Xb, keep = featurize(df.std_smiles.tolist())
    yb = df.label.values[keep].astype(float)
    smi = [df.std_smiles.iloc[i] for i in keep]

    # B: dedup + random CV
    aucs, auprs = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=92).split(Xb, yb):
        m = model(92).fit(Xb[tr], yb[tr]); p = m.predict_proba(Xb[te])[:, 1]
        aucs.append(roc_auc_score(yb[te], p)); auprs.append(average_precision_score(yb[te], p))
    B = (np.mean(aucs), np.std(aucs), np.mean(auprs), np.std(auprs), len(yb))

    # C: dedup + scaffold split, many seeds, degenerate splits skipped and counted
    aucs, auprs, skipped = [], [], 0
    for seed in range(N_SEEDS):
        tr, va, te = random_scaffold_split(smi, 0.8, 0.1, 0.1, seed=seed)
        if check_split(yb, tr, va, te, min_actives=3):
            skipped += 1; continue
        fit = np.concatenate([tr, va])
        m = model(seed).fit(Xb[fit], yb[fit]); p = m.predict_proba(Xb[te])[:, 1]
        aucs.append(roc_auc_score(yb[te], p)); auprs.append(average_precision_score(yb[te], p))
    C = (np.mean(aucs), np.std(aucs), np.mean(auprs), np.std(auprs), len(yb))

    results[f"clintox:{task}"] = {
        "A_original_random_cv_with_duplicates": A, "B_dedup_random_cv": B,
        "C_dedup_scaffold_split": C, "_standardize_report": rep.as_dict(),
        "_n_seeds_used": len(aucs), "_n_seeds_skipped_degenerate": skipped,
        "_n_actives": int(yb.sum()), "_n_inactives": int((1 - yb).sum()),
    }
    print(f"\n===== clintox : {task} =====")
    print(f"  actives={int(yb.sum())}  inactives={int((1-yb).sum())}  "
          f"({yb.mean()*100:.1f}% positive)")
    print(f"  {'protocol':38s} {'n':>5s}  {'ROC-AUC':>15s}  {'AUPR':>15s}")
    for nm, v in (("A_original_random_cv_with_duplicates", A),
                  ("B_dedup_random_cv", B), ("C_dedup_scaffold_split", C)):
        print(f"  {nm:38s} {v[4]:5d}  {v[0]:.4f} +/- {v[1]:.3f}  {v[2]:.4f} +/- {v[3]:.3f}")
    print(f"  scaffold seeds used: {len(aucs)}/{N_SEEDS} "
          f"({skipped} skipped as degenerate)   [{time.time()-t0:.0f}s]")

fp = HERE / "results/clintox_audit.json"
fp.parent.mkdir(exist_ok=True)
fp.write_text(json.dumps(results, indent=2, default=float))
print(f"\nwrote {fp}")
