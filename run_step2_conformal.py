#!/usr/bin/env python3
"""
Step 2: Mondrian conformal prediction + applicability domain.

Runs the SAME model under two splits on purpose:

  random    calibration and test are exchangeable -> the conformal guarantee
            should hold exactly. This is the positive control.
  scaffold  calibration and test are drawn from disjoint scaffold families, so
            exchangeability is VIOLATED. Whether validity survives that is an
            empirical question, and answering it honestly is a contribution:
            every QSAR paper that bolts conformal prediction onto a scaffold
            split assumes it does.

Usage:
    python run_step2_conformal.py --data data/clean/nr-ahr.csv --task label --name nr-ahr
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from sklearn.metrics import roc_auc_score, average_precision_score

from conformal import (MondrianConformalClassifier, conformal_report,
                       ecfp_bitvects, max_tanimoto_to_train, ad_error_table)
from splits import random_scaffold_split, random_stratified_split, split_diagnostics

RDLogger.DisableLog("rdApp.*")
GEN = GetMorganGenerator(radius=2, fpSize=1024)
DESC = [Descriptors.MolWt, Descriptors.NumValenceElectrons, Descriptors.MolLogP,
        Descriptors.TPSA, Descriptors.NumHDonors, Descriptors.NumHAcceptors,
        Descriptors.NumRotatableBonds, Descriptors.RingCount]

def featurize(smiles):
    X = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        X.append(np.concatenate([[float(f(m)) for f in DESC],
                                 np.array(GEN.GetFingerprint(m), dtype=float)]))
    return np.asarray(X)

def three_way(idx_tr, idx_rest, rng):
    """Split the held-out half into calibration and test."""
    idx_rest = np.array(idx_rest); rng.shuffle(idx_rest)
    half = len(idx_rest) // 2
    return idx_tr, idx_rest[:half], idx_rest[half:]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data/clean/nr-ahr.csv"))
    ap.add_argument("--task", default="label")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    args, _unknown = ap.parse_known_args()
    name = args.name or args.task
    (HERE/"results").mkdir(exist_ok=True)

    df = pd.read_csv(args.data)
    df = df[df[args.task].notna()].reset_index(drop=True)
    smi = df["std_smiles"].tolist(); y = df[args.task].values.astype(int)
    X = featurize(smi)
    fps = ecfp_bitvects(smi)
    print(f"[{name}] n={len(y)} actives={y.sum()} ({y.mean()*100:.1f}%)")

    all_reports, ad_rows, summary = [], [], []
    for mode in ["random", "scaffold"]:
        reps = []
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            if mode == "scaffold":
                tr, va, te = random_scaffold_split(smi, 0.6, 0.2, 0.2, seed=seed)
                cal, tst = va, te
            else:
                tr, va, te = random_stratified_split(y, 0.6, 0.2, 0.2, seed=seed)
                cal, tst = va, te
            m = LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=48,
                               min_child_samples=20, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.6, random_state=seed, n_jobs=2,
                               verbose=-1).fit(X[tr], y[tr])
            icp = MondrianConformalClassifier(m, classes=(0, 1)).calibrate(X[cal], y[cal])
            pv = icp.p_values(X[tst])
            rep = conformal_report(pv, y[tst]); rep["seed"] = seed; rep["split"] = mode
            reps.append(rep)

            prob = m.predict_proba(X[tst])[:, 1]
            sims = max_tanimoto_to_train([fps[i] for i in tr], [fps[i] for i in tst])
            adt = ad_error_table(sims, y[tst], prob); adt["split"] = mode; adt["seed"] = seed
            ad_rows.append(adt)
            if seed == 0:
                d = split_diagnostics(smi, tr, tst)
                summary.append({"split": mode, "mean_test_sim": float(np.nanmean(sims)),
                                "frac_unseen_scaffolds": d["frac_test_scaffolds_unseen"],
                                "roc_auc": roc_auc_score(y[tst], prob),
                                "aupr": average_precision_score(y[tst], prob)})
        all_reports.append(pd.concat(reps))

    rep = pd.concat(all_reports)
    agg = (rep.groupby(["split", "epsilon"])
              .agg({"error_rate": "mean", "error_class_1": "mean", "error_class_0": "mean",
                    "singleton_rate": "mean", "empty_rate": "mean",
                    "singleton_accuracy": "mean"}).reset_index())
    agg.to_csv(HERE/f"results/{name}_conformal_validity.csv", index=False)
    ad = pd.concat(ad_rows)
    ad_agg = (ad.groupby(["split", "sim_bin"])
                .agg({"n": "mean", "frac_of_test": "mean", "roc_auc": "mean",
                      "brier": "mean", "mean_sim": "mean"}).reset_index())
    ad_agg.to_csv(HERE/f"results/{name}_applicability_domain.csv", index=False)
    pd.DataFrame(summary).to_csv(HERE/f"results/{name}_conformal_summary.csv", index=False)

    print("\n=== VALIDITY (does empirical error track the requested epsilon?) ===")
    print(f"{'split':9s} {'eps':>5s} {'err_all':>8s} {'err_TOXIC':>10s} {'err_nontox':>11s} {'singleton':>10s} {'sing_acc':>9s}")
    for mode in ["random", "scaffold"]:
        s = agg[agg.split == mode]
        for e in [0.05, 0.10, 0.20, 0.30]:
            r = s.iloc[(s.epsilon - e).abs().argmin()]
            flag = "" if r.error_rate <= e + 0.02 else "  <-- INVALID"
            print(f"{mode:9s} {r.epsilon:5.2f} {r.error_rate:8.3f} {r.error_class_1:10.3f} "
                  f"{r.error_class_0:11.3f} {r.singleton_rate:10.3f} {r.singleton_accuracy:9.3f}{flag}")
    print("\n=== APPLICABILITY DOMAIN (error vs distance from training set) ===")
    print(ad_agg.to_string(index=False))
    print("\n=== SPLIT CHARACTER ===")
    print(pd.DataFrame(summary).to_string(index=False))

if __name__ == "__main__":
    t0=time.time(); main(); print(f"\ndone in {time.time()-t0:.0f}s")
