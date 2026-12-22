"""Combined molecular representation (Step 6 winner).

full RDKit descriptor block + ECFP4-2048 + FCFP4-2048 + MACCS-167 + Avalon-1024.
Worth +0.018 ROC-AUC and +0.049 AUPR over the original 8 descriptors + ECFP4-1024,
which is three times the advantage the voting ensemble provides.

The descriptor block is pruned and scaled by a transformer FIT ON TRAINING FOLDS
ONLY, so no information crosses the split.
"""
from __future__ import annotations
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Avalon import pyAvalonTools

from features import compute_descriptors, DescriptorPreprocessor

RDLogger.DisableLog("rdApp.*")

_ECFP4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_FCFP4 = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048,
    atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen())


def fingerprint_block(mols) -> np.ndarray:
    """Split-independent part: binary fingerprints only."""
    ecfp = np.array([list(_ECFP4.GetFingerprint(m)) for m in mols], dtype=np.float32)
    fcfp = np.array([list(_FCFP4.GetFingerprint(m)) for m in mols], dtype=np.float32)
    maccs = np.array([list(MACCSkeys.GenMACCSKeys(m)) for m in mols], dtype=np.float32)
    aval = np.array([list(pyAvalonTools.GetAvalonFP(m, 1024)) for m in mols], dtype=np.float32)
    return np.hstack([ecfp, fcfp, maccs, aval])


def descriptor_block(mols):
    """Raw descriptor DataFrame; prune/scale per split with DescriptorPreprocessor."""
    return compute_descriptors(mols)


def assemble(desc_raw, fp_block, fit_idx):
    """Fit the descriptor preprocessor on fit_idx only, then build the full matrix."""
    pp = DescriptorPreprocessor().fit(desc_raw.iloc[fit_idx])
    d = pp.transform(desc_raw).astype(np.float32)
    return np.hstack([d, fp_block]), pp
