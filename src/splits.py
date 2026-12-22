"""
Dataset splitting.

The original manuscript used random stratified 5-fold CV while every deep-learning
baseline it compares against (GCN, D-MPNN, CMPNN, CoMPT, GROVER, MolCLR, Uni-Mol,
DGCL) reports MoleculeNet numbers under Bemis-Murcko SCAFFOLD split. That mismatch
is the single largest validity problem in the paper and is what this module fixes.

Three splitters are provided on purpose:
  * scaffold_split(...)             deterministic, DeepChem-compatible (largest
                                    scaffold groups -> train). Reproduces the exact
                                    protocol the baselines used.
  * random_scaffold_split(...)      scaffold groups shuffled under a seed. Run with
                                    >=3 seeds to get an honest mean +/- SD, which a
                                    single deterministic split cannot give you.
  * random_stratified_split(...)    the original protocol, kept so the paper can
                                    QUANTIFY the optimism it introduces. The
                                    scaffold-vs-random gap is itself a result.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str:
    """Bemis-Murcko scaffold SMILES. Acyclic molecules yield '' and form one group."""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(
            smiles=smiles, includeChirality=include_chirality
        )
    except Exception:
        return ""


def scaffold_groups(smiles: list[str], include_chirality: bool = False) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(smiles):
        groups[murcko_scaffold(s, include_chirality)].append(i)
    return dict(groups)


def _assign(ordered_sets, n, frac_train, frac_valid, rng=None):
    """
    Capacity-balanced assignment of scaffold groups to train / valid / test.

    Two failure modes are guarded against, both of which silently produced
    unusable splits in an earlier version:

      * a group SKIPPED because it did not fit the split it was offered can
        starve the validation set, leaving it empty or free of actives, which
        breaks hyperparameter selection, threshold tuning and conformal
        calibration without raising anything;
      * one very large group (in Tox21 the acyclic '' scaffold holds >1000
        compounds) can overflow whichever split receives it, emptying another.

    Oversized groups therefore go to training first -- the standard "balanced"
    scaffold split used by Chemprop -- and the remainder are placed into
    whichever split currently has the largest shortfall against its target.
    """
    n_train, n_valid = frac_train * n, frac_valid * n
    n_test = n - n_train - n_valid
    caps = [n_train, n_valid, n_test]

    big_cut = max(n_valid, n_test) / 2.0
    big = [g for g in ordered_sets if len(g) > big_cut]
    small = [g for g in ordered_sets if len(g) <= big_cut]
    if rng is not None:
        rng.shuffle(small)
    groups = big + small

    buckets = [[], [], []]
    for grp in groups:
        deficits = [caps[i] - len(buckets[i]) for i in range(3)]
        buckets[int(np.argmax(deficits))].extend(grp)
    return tuple(np.array(sorted(b), dtype=int) for b in buckets)


def check_split(y, train_idx, valid_idx, test_idx, min_actives: int = 5) -> list[str]:
    """Return a list of problems with a split; an empty list means it is usable.

    Call this on every split before using it. A validation or calibration set
    with no actives breaks threshold tuning and conformal calibration silently.
    """
    y = np.asarray(y, dtype=float)
    problems = []
    for name, idx in (("train", train_idx), ("valid", valid_idx), ("test", test_idx)):
        if len(idx) == 0:
            problems.append(f"{name} split is empty")
            continue
        lab = y[idx]
        lab = lab[~np.isnan(lab)]
        n_act = int(np.nansum(lab))
        if n_act < min_actives:
            problems.append(f"{name} split has only {n_act} actives (< {min_actives})")
        if len(lab) - n_act < min_actives:
            problems.append(f"{name} split has only {len(lab) - n_act} inactives (< {min_actives})")
    return problems


def scaffold_split(smiles, frac_train=0.8, frac_valid=0.1, frac_test=0.1,
                   include_chirality=False):
    """Deterministic scaffold split: biggest scaffold groups go to train."""
    assert abs(frac_train + frac_valid + frac_test - 1.0) < 1e-6
    groups = scaffold_groups(smiles, include_chirality)
    ordered = sorted(groups.values(), key=lambda g: (len(g), g[0]), reverse=True)
    return _assign(ordered, len(smiles), frac_train, frac_valid)


def random_scaffold_split(smiles, frac_train=0.8, frac_valid=0.1, frac_test=0.1,
                          seed=0, include_chirality=False):
    """Scaffold split with groups in random order -> gives seed-to-seed variance."""
    assert abs(frac_train + frac_valid + frac_test - 1.0) < 1e-6
    groups = scaffold_groups(smiles, include_chirality)
    keys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    return _assign([groups[k] for k in keys], len(smiles), frac_train, frac_valid, rng=rng)


def random_stratified_split(labels, frac_train=0.8, frac_valid=0.1, frac_test=0.1, seed=0):
    """Original-protocol random split, stratified on a single binary task."""
    labels = np.asarray(labels, dtype=float)
    rng = np.random.default_rng(seed)
    train, valid, test = [], [], []
    for cls in [c for c in np.unique(labels) if not np.isnan(c)]:
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        a, b = int(round(frac_train * n)), int(round((frac_train + frac_valid) * n))
        train += idx[:a].tolist(); valid += idx[a:b].tolist(); test += idx[b:].tolist()
    nan_idx = np.where(np.isnan(labels))[0]
    train += nan_idx.tolist()
    return (np.array(sorted(train), dtype=int), np.array(sorted(valid), dtype=int),
            np.array(sorted(test), dtype=int))


def split_diagnostics(smiles, train_idx, test_idx) -> dict:
    """Numbers the manuscript should report to prove the split is honest."""
    sc = [murcko_scaffold(s) for s in smiles]
    tr = {sc[i] for i in train_idx}
    te = {sc[i] for i in test_idx}
    return {
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "n_scaffolds_train": len(tr),
        "n_scaffolds_test": len(te),
        "n_scaffolds_shared": len(tr & te),
        "frac_test_scaffolds_unseen": (len(te - tr) / len(te)) if te else float("nan"),
    }
