#!/usr/bin/env python3
"""
Step 2b: is conformal validity recoverable by conditioning on the applicability domain?

Step 2 showed that under scaffold split the Mondrian guarantee fails badly on the
toxic class (27-57% error against a requested 5-30%), while MARGINAL error stays
below epsilon and therefore looks fine. If that failure is driven by test compounds
lying far outside the training distribution, then restricting predictions to an
applicability domain should restore validity -- and that restriction is a concrete
operating rule a regulator or screening group can adopt.

This script tests exactly that, by recomputing conformal validity within strata of
nearest-neighbour Tanimoto similarity to the training set.
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

from conformal import (MondrianConformalClassifier, conformal_report,
                       ecfp_bitvects, max_tanimoto_to_train)
from splits import random_scaffold_split

RDLogger.DisableLog("rdApp.*")
GEN = GetMorganGenerator(radius=2, fpSize=1024)
DESC = [Descriptors.MolWt, Descriptors.NumValenceElectrons, Descriptors.MolLogP,
        Descriptors.TPSA, Descriptors.NumHDonors, Descriptors.NumHAcceptors,
        Descriptors.NumRotatableBonds, Descriptors.RingCount]

def featurize(smiles):
    X=[]
    for s in smiles:
        m=Chem.MolFromSmiles(s)
        X.append(np.concatenate([[float(f(m)) for f in DESC],
                                 np.array(GEN.GetFingerprint(m),dtype=float)]))
    return np.asarray(X)

ap=argparse.ArgumentParser()
ap.add_argument("--data",default=str(HERE / "data/clean/nr-ahr.csv"))
ap.add_argument("--task",default="label"); ap.add_argument("--name",default="nr-ahr")
ap.add_argument("--seeds",type=int,default=5)
a, _unknown = ap.parse_known_args()

df=pd.read_csv(a.data); df=df[df[a.task].notna()].reset_index(drop=True)
smi=df.std_smiles.tolist(); y=df[a.task].values.astype(int)
X=featurize(smi); fps=ecfp_bitvects(smi)

THRESH=[0.0,0.30,0.40,0.50]
rows=[]
for seed in range(a.seeds):
    tr,cal,tst=random_scaffold_split(smi,0.6,0.2,0.2,seed=seed)
    m=LGBMClassifier(n_estimators=600,learning_rate=0.05,num_leaves=48,
                     min_child_samples=20,subsample=0.8,subsample_freq=1,
                     colsample_bytree=0.6,random_state=seed,n_jobs=2,
                     verbose=-1).fit(X[tr],y[tr])
    icp=MondrianConformalClassifier(m,(0,1)).calibrate(X[cal],y[cal])
    sims=max_tanimoto_to_train([fps[i] for i in tr],[fps[i] for i in tst])
    pv=icp.p_values(X[tst])
    for t in THRESH:
        keep=sims>=t
        if keep.sum()<50 or len(np.unique(y[tst][keep]))<2: continue
        rep=conformal_report(pv[keep],y[tst][keep],epsilons=np.array([0.05,0.10,0.20,0.30]))
        rep["ad_threshold"]=t; rep["seed"]=seed
        rep["coverage_of_test"]=keep.mean(); rep["n_kept"]=int(keep.sum())
        rep["n_actives_kept"]=int(y[tst][keep].sum())
        rows.append(rep)

r=pd.concat(rows)
agg=(r.groupby(["ad_threshold","epsilon"])
       .agg(err_all=("error_rate","mean"), err_toxic=("error_class_1","mean"),
            err_nontox=("error_class_0","mean"), singleton=("singleton_rate","mean"),
            kept=("coverage_of_test","mean"), n_act=("n_actives_kept","mean"))
       .reset_index())
agg.to_csv(HERE/f"results/{a.name}_conditional_validity.csv",index=False)

print("Conformal validity under scaffold split, conditioned on applicability domain")
print("(err_toxic should be <= epsilon; 'kept' is the fraction of test compounds retained)\n")
print(f"{'AD min sim':>10s} {'eps':>5s} {'err_toxic':>10s} {'err_nontox':>11s} {'err_all':>8s} {'kept':>6s} {'n_act':>6s}   verdict")
for t in THRESH:
    s=agg[agg.ad_threshold==t]
    if s.empty: continue
    for _,x in s.iterrows():
        ok = x.err_toxic <= x.epsilon+0.03
        print(f"{t:10.2f} {x.epsilon:5.2f} {x.err_toxic:10.3f} {x.err_nontox:11.3f} "
              f"{x.err_all:8.3f} {x.kept:6.2f} {x.n_act:6.0f}   {'VALID' if ok else 'invalid'}")
    print()
