#!/usr/bin/env python3
"""
The decisive experiment: how much of the reported ROC-AUC is protocol artefact?

Holds the model fixed and varies ONLY the evaluation protocol:
  A  original  : raw file as supplied, random stratified 5-fold CV
  B  dedup     : standardized + deduplicated, random stratified 5-fold CV
  C  scaffold  : standardized + deduplicated, Bemis-Murcko scaffold split x5 seeds

Features are deliberately identical to the original pipeline (8 RDKit descriptors
+ ECFP4-1024) so the comparison isolates the protocol.
"""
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
from splits import random_scaffold_split, split_diagnostics
from paths import find_data_root

RDLogger.DisableLog("rdApp.*")
GEN = GetMorganGenerator(radius=2, fpSize=1024)
DESC = [Descriptors.MolWt, Descriptors.NumValenceElectrons, Descriptors.MolLogP,
        Descriptors.TPSA, Descriptors.NumHDonors, Descriptors.NumHAcceptors,
        Descriptors.NumRotatableBonds, Descriptors.RingCount]

def featurize(smiles):
    X, keep = [], []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None: continue
        try: d = [float(f(m)) for f in DESC]
        except Exception: continue
        X.append(np.concatenate([d, np.array(GEN.GetFingerprint(m), dtype=float)]))
        keep.append(i)
    return np.asarray(X), np.asarray(keep)

def model(seed):
    return LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=48,
                          min_child_samples=20, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.6, random_state=seed, n_jobs=2, verbose=-1)

def run(task_csv, task_name, label_col=None):
    raw = pd.read_csv(task_csv)
    # ClinTox has FDA_APPROVED / CT_TOX instead of 'label'; pick one explicitly.
    if label_col is None:
        cands = [c for c in raw.columns if c.lower() not in ("smiles", "mol_id")]
        label_col = "label" if "label" in raw.columns else cands[0]
    if label_col not in raw.columns:
        raise SystemExit(f"{task_csv.name}: no column '{label_col}'. Has: {list(raw.columns)}")
    raw = raw.rename(columns={label_col: "label"})
    print(f"  label column: {label_col}")
    out = {}

    # ---------- A: original protocol ----------
    Xa, keep = featurize(raw.smiles.tolist()); ya = raw.label.values[keep].astype(float)
    aucs, auprs = [], []
    skf = StratifiedKFold(5, shuffle=True, random_state=92)
    for tr, te in skf.split(Xa, ya):
        m = model(92).fit(Xa[tr], ya[tr]); p = m.predict_proba(Xa[te])[:, 1]
        aucs.append(roc_auc_score(ya[te], p)); auprs.append(average_precision_score(ya[te], p))
    out["A_original_random_cv_with_duplicates"] = (np.mean(aucs), np.std(aucs),
                                                   np.mean(auprs), np.std(auprs), len(ya))

    # ---------- standardize + dedup ----------
    df, rep = standardize_dataset(raw, "smiles", ["label"])
    df = df[df.label.notna()].reset_index(drop=True)
    Xb, keep = featurize(df.std_smiles.tolist())
    yb = df.label.values[keep].astype(float)
    smi = [df.std_smiles.iloc[i] for i in keep]
    out["_standardize_report"] = rep.as_dict()

    # ---------- B: dedup + random CV ----------
    aucs, auprs = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=92).split(Xb, yb):
        m = model(92).fit(Xb[tr], yb[tr]); p = m.predict_proba(Xb[te])[:, 1]
        aucs.append(roc_auc_score(yb[te], p)); auprs.append(average_precision_score(yb[te], p))
    out["B_dedup_random_cv"] = (np.mean(aucs), np.std(aucs), np.mean(auprs), np.std(auprs), len(yb))

    # ---------- C: dedup + scaffold split ----------
    aucs, auprs, unseen = [], [], []
    for seed in range(5):
        tr, va, te = random_scaffold_split(smi, 0.8, 0.1, 0.1, seed=seed)
        fit = np.concatenate([tr, va])
        m = model(seed).fit(Xb[fit], yb[fit]); p = m.predict_proba(Xb[te])[:, 1]
        aucs.append(roc_auc_score(yb[te], p)); auprs.append(average_precision_score(yb[te], p))
        unseen.append(split_diagnostics(smi, fit, te)["frac_test_scaffolds_unseen"])
    out["C_dedup_scaffold_split"] = (np.mean(aucs), np.std(aucs), np.mean(auprs), np.std(auprs), len(yb))
    out["_mean_frac_unseen_test_scaffolds"] = float(np.mean(unseen))
    return out

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Quantify protocol optimism.")
    # Defaults so the script runs with NO arguments (Spyder Run / %runfile).
    ap.add_argument("--raw-dir", default=None,
                    help="Folder of the ORIGINAL (un-deduplicated) task CSVs "
                         "(default: ./data/Tox21). MUST NOT be data/clean.")
    ap.add_argument("tasks", nargs="*", default=["nr-ahr"])
    ap.add_argument("--label-col", default=None,
                    help="For ClinTox: FDA_APPROVED or CT_TOX")
    a2, _unknown = ap.parse_known_args()
    base = (Path(a2.raw_dir) if a2.raw_dir
            else find_data_root(HERE, None, needs="Tox21") / "Tox21")
    # With no task list, audit EVERY task CSV in --raw-dir. Spyder's Run button
    # cannot pass arguments, so the no-argument default has to be the full table.
    tasks = a2.tasks or sorted(p.stem for p in Path(base).glob("*.csv"))
    print(f"[paths] reading ORIGINAL task CSVs from: {base}")
    if not base.is_dir():
        sys.exit(f"\nERROR: {base} not found.\n")
    if "clean" in base.parts:
        sys.exit("\nERROR: --raw-dir points at cleaned data. Protocol A requires the "
                 "ORIGINAL duplicate-containing CSVs, or the audit is meaningless.\n")
    allres = {}
    for t in tasks:
        t0 = time.time()
        r = run(base / f"{t}.csv", t, a2.label_col)
        allres[t] = r
        print(f"\n===== {t} =====")
        print(f"  standardization: {json.dumps(r['_standardize_report'])}")
        print(f"  {'protocol':38s} {'n':>6s}  {'ROC-AUC':>15s}  {'AUPR':>15s}")
        for k in ["A_original_random_cv_with_duplicates", "B_dedup_random_cv", "C_dedup_scaffold_split"]:
            a, sa, p, sp, n = r[k]
            print(f"  {k:38s} {n:6d}  {a:.4f} +/- {sa:.3f}  {p:.4f} +/- {sp:.3f}")
        print(f"  unseen test scaffolds under C: {r['_mean_frac_unseen_test_scaffolds']*100:.0f}%")
        print(f"  ({time.time()-t0:.0f}s)")
    (HERE / "results").mkdir(exist_ok=True)
    fp = HERE / "results/leakage_audit.json"
    merged = json.loads(fp.read_text()) if fp.exists() else {}
    merged.update(allres)
    fp.write_text(json.dumps(merged, indent=2, default=float))
