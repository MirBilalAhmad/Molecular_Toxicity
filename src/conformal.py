"""
Mondrian inductive conformal prediction + applicability domain.

Why this is the paper's contribution rather than an add-on:

  A ROC-AUC says how the model ranks a population. It says nothing about whether
  any INDIVIDUAL prediction can be trusted, which is the only question a
  toxicologist or regulator actually asks. Conformal prediction answers it with a
  finite-sample guarantee that holds under exchangeability alone -- no distributional
  assumption, no calibration curve fitting.

  Mondrian (class-conditional) calibration is what makes this work on data as
  imbalanced as Tox21 (~11% actives). A standard ICP controls error marginally,
  which it can achieve by being wrong almost exclusively on the rare toxic class --
  exactly the failure mode that matters. Mondrian ICP controls error WITHIN each
  class separately, so the guarantee on actives is explicit.

  This also replaces SMOTE: the original pipeline fought imbalance by inventing
  synthetic minority points (chemically meaningless when interpolating binary
  fingerprint bits). Mondrian calibration handles imbalance in the inference layer
  instead, with a guarantee attached, and invents nothing.

Nonconformity score: alpha = 1 - p_hat(y | x).
p-value for candidate label c:  (#{calib_c : alpha_i >= alpha(x,c)} + 1) / (n_c + 1)
Prediction set at significance eps: all c with p-value > eps.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


class MondrianConformalClassifier:
    """Class-conditional inductive conformal predictor wrapping any sklearn classifier."""

    def __init__(self, model, classes=(0, 1)):
        self.model = model
        self.classes = list(classes)
        self.calib_alpha_: dict[int, np.ndarray] = {}

    def calibrate(self, X_calib: np.ndarray, y_calib: np.ndarray) -> "MondrianConformalClassifier":
        """Store nonconformity scores separately per class. Model must already be fit."""
        proba = self.model.predict_proba(X_calib)
        y_calib = np.asarray(y_calib).astype(int)
        for k, c in enumerate(self.classes):
            idx = np.where(y_calib == c)[0]
            if len(idx) == 0:
                raise ValueError(f"calibration set contains no examples of class {c}")
            self.calib_alpha_[c] = np.sort(1.0 - proba[idx, k])
        return self

    def p_values(self, X: np.ndarray) -> np.ndarray:
        """(n_samples, n_classes) conformal p-values."""
        proba = self.model.predict_proba(X)
        out = np.zeros((len(X), len(self.classes)))
        for k, c in enumerate(self.classes):
            a_cal = self.calib_alpha_[c]
            n = len(a_cal)
            alpha = 1.0 - proba[:, k]
            # count calibration alphas >= alpha, via sorted array
            ge = n - np.searchsorted(a_cal, alpha, side="left")
            out[:, k] = (ge + 1.0) / (n + 1.0)
        return out

    def predict_set(self, X: np.ndarray, epsilon: float = 0.1) -> np.ndarray:
        """Binary (n_samples, n_classes) membership matrix of the prediction set."""
        return (self.p_values(X) > epsilon).astype(np.int8)


def conformal_report(p_vals: np.ndarray, y_true: np.ndarray, classes=(0, 1),
                     epsilons=np.arange(0.01, 0.51, 0.01)) -> "pd.DataFrame":
    """
    Validity and efficiency across significance levels.

    error_rate  should track epsilon (validity)
    class_k_error  should ALSO track epsilon -- this is the Mondrian guarantee and
                   the number that matters for the rare toxic class
    singleton   fraction of compounds given a confident single-label call (efficiency)
    empty       fraction flagged as outside anything the model can speak to
    """
    import pandas as pd
    classes = list(classes)
    y_true = np.asarray(y_true).astype(int)
    rows = []
    for eps in epsilons:
        S = (p_vals > eps).astype(np.int8)
        size = S.sum(axis=1)
        truth_col = np.array([classes.index(v) for v in y_true])
        covered = S[np.arange(len(S)), truth_col] == 1
        row = {
            "epsilon": float(eps),
            "error_rate": float(1 - covered.mean()),
            "singleton_rate": float((size == 1).mean()),
            "empty_rate": float((size == 0).mean()),
            "both_rate": float((size == 2).mean()),
            "avg_set_size": float(size.mean()),
        }
        for k, c in enumerate(classes):
            m = y_true == c
            row[f"error_class_{c}"] = float(1 - covered[m].mean()) if m.any() else np.nan
            row[f"n_class_{c}"] = int(m.sum())
        # accuracy among confident singleton calls only
        single = size == 1
        if single.any():
            pred = np.array([classes[int(np.argmax(s))] for s in S[single]])
            row["singleton_accuracy"] = float((pred == y_true[single]).mean())
        else:
            row["singleton_accuracy"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Applicability domain
# --------------------------------------------------------------------------

def ecfp_bitvects(smiles: list[str], radius: int = 2, n_bits: int = 2048):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out.append(gen.GetFingerprint(m) if m is not None else None)
    return out


def max_tanimoto_to_train(train_fps, test_fps) -> np.ndarray:
    """Nearest-neighbour Tanimoto similarity of each test compound to the training set."""
    train_fps = [f for f in train_fps if f is not None]
    sims = np.zeros(len(test_fps))
    for i, fp in enumerate(test_fps):
        if fp is None:
            sims[i] = np.nan; continue
        sims[i] = max(DataStructs.BulkTanimotoSimilarity(fp, train_fps))
    return sims


def ad_error_table(sims: np.ndarray, y_true: np.ndarray, y_prob: np.ndarray,
                   bins=(0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01)) -> "pd.DataFrame":
    """
    Does predictive error actually rise as compounds get further from the training
    set? If it does, the similarity threshold is a usable applicability domain and
    can be reported as an operating rule.
    """
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (sims >= lo) & (sims < hi)
        if m.sum() < 10:
            continue
        yt, yp = y_true[m], y_prob[m]
        try:
            auc = roc_auc_score(yt, yp) if len(np.unique(yt)) > 1 else np.nan
        except ValueError:
            auc = np.nan
        rows.append({
            "sim_bin": f"[{lo:.2f},{hi:.2f})", "n": int(m.sum()),
            "frac_of_test": float(m.mean()), "actives": int(yt.sum()),
            "roc_auc": auc, "brier": float(np.mean((yp - yt) ** 2)),
            "mean_sim": float(np.nanmean(sims[m])),
        })
    return pd.DataFrame(rows)
