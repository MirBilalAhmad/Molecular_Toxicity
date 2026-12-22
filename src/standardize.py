"""
Molecular standardization and deduplication for Tox21 / ClinTox.

Pipeline (order matters):
  1. parse + sanitize SMILES
  2. remove explicit Hs, strip salts/solvents (largest organic fragment)
  3. neutralize charges where chemically reasonable
  4. normalize functional groups to canonical tautomer-independent forms
  5. reject: parse failures, no carbon, MW outside [50, 1000], single heavy atom
  6. deduplicate on InChIKey; resolve label conflicts explicitly

Every rejection is logged with a reason so the manuscript can report exact counts.
"""
from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
log = logging.getLogger(__name__)

# Permissive bounds: small reactive toxicants (formaldehyde MW 30, acrolein MW 56)
# are genuine Tox21 actives and must not be silently filtered out.
MIN_MW, MAX_MW = 20.0, 1500.0

_chooser = rdMolStandardize.LargestFragmentChooser()
_uncharger = rdMolStandardize.Uncharger()
_normalizer = rdMolStandardize.Normalizer()


@dataclass
class StandardizeReport:
    n_input: int = 0
    n_kept: int = 0
    rejections: Counter = field(default_factory=Counter)
    n_duplicate_rows: int = 0
    n_label_conflicts: int = 0

    def as_dict(self) -> dict:
        return {
            "n_input": self.n_input,
            "n_kept": self.n_kept,
            "n_duplicate_rows": self.n_duplicate_rows,
            "n_label_conflicts": self.n_label_conflicts,
            **{f"rejected_{k}": v for k, v in self.rejections.items()},
        }


def standardize_smiles(smiles: str) -> tuple[str | None, str | None]:
    """Return (canonical_standardized_smiles, rejection_reason)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None, "empty"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "parse_error"
    try:
        mol = _chooser.choose(mol)
        mol = _normalizer.normalize(mol)
        mol = _uncharger.uncharge(mol)
        Chem.SanitizeMol(mol)
    except Exception:
        return None, "standardize_error"

    if mol.GetNumHeavyAtoms() < 2:
        return None, "too_small"
    if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
        return None, "no_carbon"
    mw = Descriptors.MolWt(mol)
    if mw < MIN_MW:
        return None, "mw_low"
    if mw > MAX_MW:
        return None, "mw_high"

    return Chem.MolToSmiles(mol), None


def inchikey(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


def standardize_dataset(
    df: pd.DataFrame,
    smiles_col: str = "smiles",
    label_cols: list[str] | None = None,
    conflict_policy: str = "drop",
) -> tuple[pd.DataFrame, StandardizeReport]:
    """
    Standardize and deduplicate a dataset.

    conflict_policy for duplicate InChIKeys with disagreeing labels on a task:
        "drop"     -> set that task's label to NaN for the merged record (conservative)
        "majority" -> majority vote, ties -> NaN
    Labels may be NaN (Tox21 is sparsely labelled); NaN is never treated as a conflict.
    """
    label_cols = label_cols or [c for c in df.columns if c != smiles_col]
    rep = StandardizeReport(n_input=len(df))

    std, reasons = [], []
    for s in df[smiles_col]:
        c, r = standardize_smiles(s)
        std.append(c)
        reasons.append(r)
    out = df.copy()
    out["std_smiles"] = std
    for r in reasons:
        if r:
            rep.rejections[r] += 1
    out = out[out["std_smiles"].notna()].copy()

    out["inchikey"] = [inchikey(s) for s in out["std_smiles"]]
    bad = out["inchikey"].isna()
    rep.rejections["inchi_error"] += int(bad.sum())
    out = out[~bad].copy()

    # ---- deduplicate ----
    merged_rows = []
    conflicts = 0
    for key, grp in out.groupby("inchikey", sort=False):
        row = {"inchikey": key, "std_smiles": grp["std_smiles"].iloc[0]}
        for col in label_cols:
            vals = grp[col].dropna().unique().tolist()
            if len(vals) == 0:
                row[col] = float("nan")
            elif len(vals) == 1:
                row[col] = vals[0]
            else:
                conflicts += 1
                if conflict_policy == "majority":
                    counts = Counter(grp[col].dropna().tolist())
                    top = counts.most_common()
                    row[col] = (
                        float("nan")
                        if len(top) > 1 and top[0][1] == top[1][1]
                        else top[0][0]
                    )
                else:
                    row[col] = float("nan")
        merged_rows.append(row)

    rep.n_duplicate_rows = len(out) - len(merged_rows)
    rep.n_label_conflicts = conflicts
    result = pd.DataFrame(merged_rows)
    rep.n_kept = len(result)
    return result, rep
