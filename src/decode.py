"""
Decode ECFP bits back to the chemistry that set them.

This is what turns "FP_875 is important" (uninterpretable, and the central weakness
of the original manuscript's SHAP section) into "FP_875 is an aromatic nitro group,
present in N compounds, enriched in actives with odds ratio X".

For a bit b set by atom a at radius r in molecule m:
  env  = FindAtomEnvironmentOfRadiusN(m, r, a)   -> bond indices
  sub  = PathToSubmol(m, env)                    -> the actual fragment
  key  = canonical SMILES of sub (with the central atom flagged)
Bits are aggregated across the whole dataset so each bit gets one consensus
fragment plus the frequency of every alternative fragment that collides into it
(bit collisions are real at 1024-2048 bits and must be reported, not hidden).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


@dataclass
class BitChemistry:
    bit: int
    n_molecules: int = 0
    fragments: Counter = field(default_factory=Counter)   # smiles -> count
    radii: Counter = field(default_factory=Counter)
    example: tuple[str, int, int] | None = None           # (smiles, atom_idx, radius)

    @property
    def consensus_fragment(self) -> str:
        return self.fragments.most_common(1)[0][0] if self.fragments else ""

    @property
    def purity(self) -> float:
        """Fraction of occurrences explained by the consensus fragment.
        < 1.0 means this bit is a collision of distinct substructures."""
        tot = sum(self.fragments.values())
        return self.fragments.most_common(1)[0][1] / tot if tot else float("nan")

    @property
    def n_colliding_fragments(self) -> int:
        return len(self.fragments)


def environment_smiles(mol: Chem.Mol, atom_idx: int, radius: int) -> str | None:
    """Canonical SMILES of the circular atom environment that sets a Morgan bit."""
    if radius == 0:
        a = mol.GetAtomWithIdx(atom_idx)
        sym = a.GetSymbol().lower() if a.GetIsAromatic() else a.GetSymbol()
        return f"[{sym};D{a.GetDegree()};H{a.GetTotalNumHs()}]"
    env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom_idx)
    if not env:
        return None
    amap: dict[int, int] = {}
    try:
        sub = Chem.PathToSubmol(mol, env, atomMap=amap)
        if atom_idx not in amap:
            return None
        return Chem.MolToSmiles(sub, rootedAtAtom=amap[atom_idx], canonical=True)
    except Exception:
        return None


def decode_bits(
    smiles: list[str],
    mols: list[Chem.Mol],
    bitinfos: list[dict],
    bits_of_interest: set[int] | None = None,
) -> dict[int, BitChemistry]:
    """Aggregate bit -> fragment chemistry across a dataset."""
    out: dict[int, BitChemistry] = {}
    seen_mol = defaultdict(set)
    for i, (smi, mol, bi) in enumerate(zip(smiles, mols, bitinfos)):
        for bit, occurrences in bi.items():
            if bits_of_interest is not None and bit not in bits_of_interest:
                continue
            rec = out.setdefault(bit, BitChemistry(bit=bit))
            if i not in seen_mol[bit]:
                seen_mol[bit].add(i)
                rec.n_molecules += 1
            for atom_idx, radius in occurrences:
                frag = environment_smiles(mol, atom_idx, radius)
                if frag:
                    rec.fragments[frag] += 1
                    rec.radii[radius] += 1
                    if rec.example is None:
                        rec.example = (smi, atom_idx, radius)
    return out


def bit_alert_overlap(
    mols: list[Chem.Mol],
    bitinfos: list[dict],
    bit: int,
    alert_name: str,
) -> float:
    """
    Fraction of this bit's occurrences whose atom environment overlaps a given
    structural alert. High overlap = the model learned a known toxicophore
    rather than a dataset artefact.
    """
    from alerts import _COMPILED
    patt = _COMPILED.get(alert_name)
    if patt is None:
        return float("nan")
    hits = tot = 0
    for mol, bi in zip(mols, bitinfos):
        if bit not in bi:
            continue
        matches = mol.GetSubstructMatches(patt)
        if not matches:
            tot += len(bi[bit]); continue
        alert_atoms = {a for m in matches for a in m}
        for atom_idx, radius in bi[bit]:
            tot += 1
            env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom_idx) if radius else []
            env_atoms = {atom_idx}
            for b in env:
                bd = mol.GetBondWithIdx(b)
                env_atoms.add(bd.GetBeginAtomIdx()); env_atoms.add(bd.GetEndAtomIdx())
            if env_atoms & alert_atoms:
                hits += 1
    return hits / tot if tot else float("nan")
