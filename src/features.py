"""
Featurization: full RDKit descriptor block + ECFP with bit provenance retained.

Two deliberate departures from the original manuscript:
  * the descriptor block is the complete RDKit set (~210), not 8 hand-picked ones,
    with constant / correlated / undefined columns removed by a transformer that is
    FIT ON TRAINING FOLDS ONLY (the 8-descriptor choice was arbitrary and the
    original pipeline had no documented leak control on feature selection);
  * bitInfo is retained for every molecule so that each ECFP bit can later be
    decoded back to the atom environments that set it (src/decode.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

DESCRIPTOR_NAMES = [n for n, _ in Descriptors.descList]
_DESC_FUNCS = dict(Descriptors.descList)


def compute_descriptors(mols: list[Chem.Mol]) -> pd.DataFrame:
    """Full RDKit descriptor block. Failures become NaN rather than killing the row."""
    rows = []
    for m in mols:
        row = {}
        for name in DESCRIPTOR_NAMES:
            try:
                v = _DESC_FUNCS[name](m)
                row[name] = float(v) if np.isfinite(v) else np.nan
            except Exception:
                row[name] = np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=DESCRIPTOR_NAMES)


class DescriptorPreprocessor:
    """Fit on training folds only: drop sparse/constant/correlated cols, impute, scale."""

    def __init__(self, max_nan_frac: float = 0.10, corr_threshold: float = 0.95):
        self.max_nan_frac = max_nan_frac
        self.corr_threshold = corr_threshold
        self.keep_: list[str] = []
        self.medians_: pd.Series | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame) -> "DescriptorPreprocessor":
        cols = [c for c in X.columns if X[c].isna().mean() <= self.max_nan_frac]
        Xs = X[cols]
        med = Xs.median(numeric_only=True)
        Xf = Xs.fillna(med)
        cols = [c for c in cols if Xf[c].std(ddof=0) > 1e-12]
        Xf = Xf[cols]

        # greedy correlation pruning, keeping the earlier (more standard) descriptor
        corr = np.corrcoef(Xf.values, rowvar=False)
        corr = np.nan_to_num(corr)
        drop = set()
        for i in range(len(cols)):
            if cols[i] in drop:
                continue
            for j in range(i + 1, len(cols)):
                if cols[j] not in drop and abs(corr[i, j]) >= self.corr_threshold:
                    drop.add(cols[j])
        self.keep_ = [c for c in cols if c not in drop]
        self.medians_ = med[self.keep_]
        Xk = Xf[self.keep_].values
        self.mean_ = Xk.mean(axis=0)
        self.std_ = np.where(Xk.std(axis=0) < 1e-12, 1.0, Xk.std(axis=0))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xk = X[self.keep_].fillna(self.medians_).values.astype(np.float64)
        return (Xk - self.mean_) / self.std_

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)


class ECFPFeaturizer:
    """Morgan/ECFP fingerprints that keep bit -> atom-environment provenance."""

    def __init__(self, radius: int = 2, n_bits: int = 2048, use_counts: bool = False):
        self.radius = radius
        self.n_bits = n_bits
        self.use_counts = use_counts
        self.gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=n_bits
        )

    @property
    def names(self) -> list[str]:
        return [f"FP_{i}" for i in range(self.n_bits)]

    def transform(self, mols: list[Chem.Mol], keep_bitinfo: bool = True):
        X = np.zeros((len(mols), self.n_bits), dtype=np.float32 if self.use_counts else np.uint8)
        bitinfos: list[dict] = []
        for i, m in enumerate(mols):
            ao = rdFingerprintGenerator.AdditionalOutput()
            if keep_bitinfo:
                ao.AllocateBitInfoMap()
            if self.use_counts:
                fp = self.gen.GetCountFingerprint(m, additionalOutput=ao)
                for b, c in fp.GetNonzeroElements().items():
                    X[i, b] = c
            else:
                fp = self.gen.GetFingerprint(m, additionalOutput=ao)
                X[i, list(fp.GetOnBits())] = 1
            bitinfos.append(dict(ao.GetBitInfoMap()) if keep_bitinfo else {})
        return X, bitinfos


def mols_from_smiles(smiles: list[str]) -> list[Chem.Mol]:
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    if any(m is None for m in mols):
        bad = [s for s, m in zip(smiles, mols) if m is None]
        raise ValueError(f"{len(bad)} unparseable SMILES reached featurization: {bad[:5]}")
    return mols
