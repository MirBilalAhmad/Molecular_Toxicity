#!/usr/bin/env python3
"""
STEP B - all five models, Optuna-tuned, plus the soft-voting ensemble.

Reads cached features from data/features (run build_features.py first).

Protocol, corrected throughout:
  * cleaned, deduplicated data; Bemis-Murcko scaffold splits over several seeds
  * Optuna tuning INSIDE each split against a validation set drawn from the
    training scaffolds, maximising validation AUPR. The original pipeline loaded
    pre-tuned parameters from disk outside the CV loop, which selects them on the
    full dataset and then evaluates on it.
  * descriptor pruning/imputation/scaling fit on the training folds only
  * decision threshold tuned on validation (max MCC), not fixed at 0.5
  * full metric set: ROC-AUC, AUPR, MCC, F1, balanced accuracy, sensitivity,
    specificity; paired t-tests of every model against the ensemble

SEARCH-SPACE NOTE: on a 5,500-column sparse fingerprint matrix, the column-sampling
parameters dominate runtime. RandomForest/ExtraTrees max_features and CatBoost rsm
are therefore searched over the low ranges appropriate to sparse binary features
(~0.005-0.05, i.e. tens of columns per split) rather than the dense-data defaults.
This is both far faster and, for fingerprints, usually better.

    python run_ensemble_optuna.py --all --seeds 3 --trials 20
"""
from __future__ import annotations
import argparse, sys, time, warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, optuna
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, matthews_corrcoef,
                             f1_score, balanced_accuracy_score, confusion_matrix)
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from splits import random_scaffold_split, check_split
from features import DescriptorPreprocessor

optuna.logging.set_verbosity(optuna.logging.WARNING)

ap = argparse.ArgumentParser()
ap.add_argument("--features-dir", default=str(HERE / "data/features"))
ap.add_argument("--task", default="nr-ahr")
ap.add_argument("--all", action="store_true")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--trials", type=int, default=20)
ap.add_argument("--models", default="RandomForest,ExtraTrees,XGBoost,LightGBM,CatBoost")
args, _ = ap.parse_known_args()
MODELS = [m.strip() for m in args.models.split(",") if m.strip()]


def suggest(trial, name, seed):
    if name in ("RandomForest", "ExtraTrees"):
        cls = RandomForestClassifier if name == "RandomForest" else ExtraTreesClassifier
        return cls(n_estimators=trial.suggest_int("n_estimators", 300, 900, step=300),
                   max_depth=trial.suggest_categorical("max_depth", [20, 40, None]),
                   min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 6),
                   max_features=trial.suggest_float("max_features", 0.004, 0.05, log=True),
                   class_weight="balanced", n_jobs=2, random_state=seed)
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 300, 900, step=300),
            max_depth=trial.suggest_int("max_depth", 4, 12),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 30),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.05, 0.5, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            eval_metric="logloss", tree_method="hist", n_jobs=2, random_state=seed)
    if name == "LightGBM":
        return LGBMClassifier(
            n_estimators=trial.suggest_int("n_estimators", 300, 900, step=300),
            num_leaves=trial.suggest_int("num_leaves", 16, 128, log=True),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 60),
            subsample=trial.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.05, 0.5, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            class_weight="balanced", n_jobs=2, random_state=seed, verbose=-1)
    if name == "CatBoost":
        return CatBoostClassifier(
            iterations=trial.suggest_int("iterations", 300, 900, step=300),
            depth=trial.suggest_int("depth", 4, 8),
            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            rsm=trial.suggest_float("rsm", 0.02, 0.15, log=True),
            boosting_type="Plain", max_ctr_complexity=1, border_count=64,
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



def safe_to_csv(df, path, label=""):
    """Write a CSV, surviving Windows file locks (Excel open, OneDrive syncing).

    A PermissionError at the end of a 20-hour run must not destroy the results,
    so fall back to a timestamped filename and keep going.
    """
    path = Path(path)
    try:
        df.to_csv(path, index=path.name.endswith("summary.csv"))
        return path
    except PermissionError:
        alt = path.with_name(f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")
        try:
            df.to_csv(alt, index=path.name.endswith("summary.csv"))
            print(f"  !! {path.name} is locked (open in Excel, or OneDrive syncing).")
            print(f"     Wrote {alt.name} instead.")
            return alt
        except Exception as e:
            print(f"  !! could not write {label or path.name}: {e}")
            return None


def run_task(npz_path, col_idx, name):
    z = np.load(npz_path, allow_pickle=True)
    FP = z["fp"]; DRAW = pd.DataFrame(z["desc"], columns=list(z["desc_cols"]))
    smi = list(z["smiles"]); Y = z["labels"][:, col_idx]
    keep = ~np.isnan(Y)
    FP, DRAW, Y = FP[keep], DRAW[keep].reset_index(drop=True), Y[keep].astype(int)
    smi = [s for s, k in zip(smi, keep) if k]
    print(f"\n===== {name} =====  n={len(Y)} actives={Y.sum()} ({Y.mean()*100:.1f}%)  "
          f"features={FP.shape[1]}+desc")

    rows = []
    for seed in range(args.seeds):
        tr, va, te = random_scaffold_split(smi, 0.8, 0.1, 0.1, seed=seed)
        if check_split(Y, tr, va, te, min_actives=5):
            print(f"  seed {seed}: degenerate split, skipped"); continue
        fit = np.concatenate([tr, va])
        pp = DescriptorPreprocessor().fit(DRAW.iloc[fit])       # train-only fit
        X = np.hstack([pp.transform(DRAW).astype(np.float32), FP])

        preds, preds_va = {}, {}
        for mname in MODELS:
            t0 = time.time()
            def obj(trial, mname=mname):
                m = suggest(trial, mname, seed).fit(X[tr], Y[tr])
                return average_precision_score(Y[va], m.predict_proba(X[va])[:, 1])
            st = optuna.create_study(direction="maximize",
                                     sampler=optuna.samplers.TPESampler(seed=seed))
            st.optimize(obj, n_trials=args.trials, show_progress_bar=False)
            best = suggest(optuna.trial.FixedTrial(st.best_params), mname, seed)
            best.fit(X[fit], Y[fit])
            p_va = best.predict_proba(X[va])[:, 1]; p_te = best.predict_proba(X[te])[:, 1]
            preds[mname] = p_te; preds_va[mname] = p_va
            r = metrics(Y[te], p_te, best_threshold(Y[va], p_va))
            r.update(model=mname, seed=seed, secs=round(time.time()-t0, 1),
                     val_aupr=round(st.best_value, 4), params=str(st.best_params))
            rows.append(r)
            print(f"    {mname:14s} auc={r['roc_auc']:.4f} aupr={r['aupr']:.4f} "
                  f"[{r['secs']:.0f}s]")

        # Ensemble threshold is tuned on VALIDATION, exactly as for the individual
        # models. An earlier version took a quantile of the TEST predictions, which
        # let the ensemble see the test distribution the individual models never
        # saw -- a transductive advantage that inflated its sensitivity.
        p_te = np.mean([preds[m] for m in MODELS], axis=0)
        p_va_ens = np.mean([preds_va[m] for m in MODELS], axis=0)
        r = metrics(Y[te], p_te, best_threshold(Y[va], p_va_ens))
        r.update(model="VotingEnsemble", seed=seed, secs=0.0, val_aupr=np.nan, params="")
        rows.append(r)
        print(f"    {'VotingEnsemble':14s} auc={r['roc_auc']:.4f} aupr={r['aupr']:.4f}")
    return pd.DataFrame(rows).assign(task=name)


files = sorted(Path(args.features_dir).glob("*.npz"))
if not args.all:
    files = [f for f in files if f.stem == args.task]
if not files:
    sys.exit(f"ERROR: no feature files. Run build_features.py first.")

# Checkpoint after EVERY task: a 20-hour run must not lose 13 completed
# endpoints because the 14th failed, or the machine slept.
ckpt = HERE/"results/ensemble_optuna_raw.csv"
allr = []
for f in files:
    cols = list(np.load(f, allow_pickle=True)["label_cols"])
    for j, c in enumerate(cols):
        nm = f.stem if len(cols) == 1 else f"{f.stem}:{c}"
        allr.append(run_task(f, j, nm))
        part = pd.concat(allr, ignore_index=True)
        prev = pd.read_csv(ckpt) if ckpt.exists() else None
        if prev is not None:
            prev = prev[~prev.task.isin(set(part.task.unique()))]
            part = pd.concat([prev, part], ignore_index=True)
        safe_to_csv(part, ckpt, "checkpoint")
        print(f"  [checkpoint] {part.task.nunique()} task(s) saved")

new_res = pd.concat(allr, ignore_index=True)
(HERE/"results").mkdir(exist_ok=True)

# MERGE with anything already on disk, so running one endpoint at a time
# accumulates instead of overwriting. Re-running a task replaces only that task.
raw_path = HERE/"results/ensemble_optuna_raw.csv"
if raw_path.exists():
    old_res = pd.read_csv(raw_path)
    done = set(new_res.task.unique())
    kept = old_res[~old_res.task.isin(done)]
    res = pd.concat([kept, new_res], ignore_index=True)
    print(f"\n[merge] kept {kept.task.nunique()} previous task(s), "
          f"replaced/added {len(done)}: {sorted(done)}")
else:
    res = new_res
safe_to_csv(res, raw_path, "raw results")
print(f"[merge] file now holds {res.task.nunique()} tasks: {sorted(res.task.unique())}")
M = ["roc_auc","aupr","mcc","f1","balanced_acc","sensitivity","specificity"]
agg = res.groupby("model")[M].agg(["mean","std"]).round(4)
print(f"\n{agg.to_string()}")
safe_to_csv(agg, HERE/"results/ensemble_optuna_summary.csv", "summary")
from scipy.stats import ttest_rel
ens = res[res.model=="VotingEnsemble"].sort_values(["task","seed"])
print("\npaired vs VotingEnsemble:")
for mname in MODELS:
    a = res[res.model==mname].sort_values(["task","seed"])
    if len(a) != len(ens): continue
    d = a.roc_auc.values - ens.roc_auc.values
    p = ttest_rel(a.roc_auc.values, ens.roc_auc.values).pvalue
    verdict = "ensemble better" if (p < 0.05 and d.mean() < 0) else ("better" if p < 0.05 else "no difference")
    print(f"  {mname:14s} Δ={d.mean():+.4f}  p={p:.3f}  {verdict}")
print(f"\nwrote results/ensemble_optuna_raw.csv and ensemble_optuna_summary.csv")
