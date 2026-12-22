#!/usr/bin/env python3
"""
STEP 7 - the paper's final Results table.

Combined feature set (Step 6) + Optuna-tuned models + soft-voting ensemble,
under the corrected protocol:

  * cleaned, deduplicated data; Bemis-Murcko scaffold splits, several seeds
  * Optuna tuning INSIDE each split on a validation set drawn from the training
    scaffolds, maximising validation AUPR. The original pipeline loaded pre-tuned
    parameters from disk outside the CV loop, selecting them on the full dataset.
  * descriptor pruning/scaling fit on training folds only
  * decision threshold tuned on validation (max MCC), not fixed at 0.5
  * full metric set + paired tests against the ensemble

Defaults are sized to run in reasonable time. --models lets you drop the two
slowest and weakest learners (RandomForest, ExtraTrees) for a ~4x speedup.
"""
from __future__ import annotations
import argparse, sys, time, warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, optuna
from rdkit import Chem, RDLogger
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, matthews_corrcoef,
                             f1_score, balanced_accuracy_score, confusion_matrix)
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from splits import random_scaffold_split, check_split
from featureset import fingerprint_block, descriptor_block, assemble

RDLogger.DisableLog("rdApp.*")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(HERE / "data/clean/nr-ahr.csv"))
ap.add_argument("--task", default="label")
ap.add_argument("--name", default=None)
ap.add_argument("--all", action="store_true")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--trials", type=int, default=20, help="Optuna trials per model per split")
ap.add_argument("--models", default="XGBoost,LightGBM,CatBoost,RandomForest,ExtraTrees")
args, _ = ap.parse_known_args()
MODELS = [m.strip() for m in args.models.split(",") if m.strip()]


def suggest(trial, name, seed):
    if name in ("RandomForest", "ExtraTrees"):
        cls = RandomForestClassifier if name == "RandomForest" else ExtraTreesClassifier
        return cls(n_estimators=trial.suggest_int("n_estimators", 300, 900, step=200),
                   max_depth=trial.suggest_categorical("max_depth", [10, 20, 30, None]),
                   min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 8),
                   max_features=trial.suggest_float("max_features", 0.1, 0.6),
                   class_weight="balanced", n_jobs=2, random_state=seed)
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 300, 900, step=200),
            max_depth=trial.suggest_int("max_depth", 4, 12),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 30),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.1, 0.8),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            eval_metric="logloss", tree_method="hist", n_jobs=2, random_state=seed)
    if name == "LightGBM":
        return LGBMClassifier(
            n_estimators=trial.suggest_int("n_estimators", 300, 900, step=200),
            num_leaves=trial.suggest_int("num_leaves", 16, 128, log=True),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 60),
            subsample=trial.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.1, 0.8),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            class_weight="balanced", n_jobs=2, random_state=seed, verbose=-1)
    if name == "CatBoost":
        return CatBoostClassifier(
            iterations=trial.suggest_int("iterations", 300, 900, step=200),
            depth=trial.suggest_int("depth", 4, 9),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            rsm=trial.suggest_float("rsm", 0.1, 0.8),
            auto_class_weights="Balanced", verbose=0, thread_count=2,
            random_seed=seed, allow_writing_files=False)
    raise ValueError(name)


def metrics(y, score, thr):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(roc_auc=roc_auc_score(y, score), aupr=average_precision_score(y, score),
                mcc=matthews_corrcoef(y, pred), f1=f1_score(y, pred, zero_division=0),
                balanced_acc=balanced_accuracy_score(y, pred),
                sensitivity=tp/(tp+fn) if tp+fn else np.nan,
                specificity=tn/(tn+fp) if tn+fp else np.nan)


def best_threshold(y, s):
    cand = np.quantile(s, np.linspace(0.50, 0.995, 100))
    best, bt = -2, cand[0]
    for t in cand:
        m = matthews_corrcoef(y, (s >= t).astype(int))
        if m > best: best, bt = m, t
    return bt


def run_task(path, col, name):
    df = pd.read_csv(path); df = df[df[col].notna()].reset_index(drop=True)
    smi = df.std_smiles.tolist(); y = df[col].values.astype(int)
    mols = [Chem.MolFromSmiles(s) for s in smi]
    FPB = fingerprint_block(mols); DRAW = descriptor_block(mols)
    print(f"\n===== {name} =====  n={len(y)} actives={y.sum()} ({y.mean()*100:.1f}%)")

    rows = []
    for seed in range(args.seeds):
        tr, va, te = random_scaffold_split(smi, 0.8, 0.1, 0.1, seed=seed)
        if check_split(y, tr, va, te, min_actives=5):
            print(f"  seed {seed}: degenerate split, skipped"); continue
        fit = np.concatenate([tr, va])
        X, _ = assemble(DRAW, FPB, fit)
        preds = {}
        for mname in MODELS:
            t0 = time.time()
            def obj(trial, mname=mname):
                m = suggest(trial, mname, seed).fit(X[tr], y[tr])
                return average_precision_score(y[va], m.predict_proba(X[va])[:, 1])
            st = optuna.create_study(direction="maximize",
                                     sampler=optuna.samplers.TPESampler(seed=seed))
            st.optimize(obj, n_trials=args.trials, show_progress_bar=False)
            best = suggest(optuna.trial.FixedTrial(st.best_params), mname, seed)
            best.fit(X[fit], y[fit])
            p_va = best.predict_proba(X[va])[:, 1]; p_te = best.predict_proba(X[te])[:, 1]
            preds[mname] = p_te
            r = metrics(y[te], p_te, best_threshold(y[va], p_va))
            r.update(model=mname, seed=seed, secs=round(time.time()-t0, 1),
                     best_val_aupr=round(st.best_value, 4))
            rows.append(r)
        p_te = np.mean([preds[m] for m in MODELS], axis=0)
        r = metrics(y[te], p_te, np.quantile(p_te, 1 - y[fit].mean()))
        r.update(model="VotingEnsemble", seed=seed, secs=0.0, best_val_aupr=np.nan)
        rows.append(r)
        print("  seed %d  " % seed + "  ".join(
            f"{x['model'][:6]}={x['roc_auc']:.3f}" for x in rows if x["seed"] == seed))
    return pd.DataFrame(rows).assign(task=name)


files = sorted((HERE/"data/clean").glob("*.csv")) if args.all else [Path(args.data)]
files = [f for f in files if "multitask" not in f.stem]
allr = []
for f in files:
    cols = [c for c in pd.read_csv(f, nrows=1).columns
            if c not in {"inchikey","std_smiles","scaffold","smiles","mol_id"}]
    for col in cols:
        allr.append(run_task(f, col, f.stem if len(cols) == 1 else f"{f.stem}:{col}"))

res = pd.concat(allr, ignore_index=True)
res.to_csv(HERE/"results/step7_final_raw.csv", index=False)
M = ["roc_auc","aupr","mcc","f1","balanced_acc","sensitivity","specificity"]
agg = res.groupby("model")[M].agg(["mean","std"]).round(4)
print(f"\n{agg.to_string()}")
agg.to_csv(HERE/"results/step7_final_summary.csv")
from scipy.stats import ttest_rel
ens = res[res.model=="VotingEnsemble"].sort_values(["task","seed"])
print("\npaired vs VotingEnsemble:")
for mname in MODELS:
    a = res[res.model==mname].sort_values(["task","seed"])
    if len(a) != len(ens): continue
    d = a.roc_auc.values - ens.roc_auc.values
    p = ttest_rel(a.roc_auc.values, ens.roc_auc.values).pvalue
    print(f"  {mname:14s} Δ={d.mean():+.4f}  p={p:.3f}")
print(f"\nmean tuning time per model per split: {res[res.secs>0].secs.mean():.0f}s")
