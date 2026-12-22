"""
Curated structural-alert (toxicophore) library.

Sources for the SMARTS patterns:
  [K] Kazius, McGuire & Bursi, J. Med. Chem. 2005, 48, 312-320  (mutagenicity toxicophores)
  [B] Brenk et al., ChemMedChem 2008, 3, 435-444                (unwanted/reactive fragments)
  [S] Sushko et al., J. Chem. Inf. Model. 2012, 52, 2310-2316   (ToxAlerts compilation)
  [A] AhR pharmacology: planar polyaromatic / halogenated-aromatic / flavonoid ligands
      (Denison & Nagy, Annu. Rev. Pharmacol. Toxicol. 2003, 43, 309-334)

Each alert carries a positive control that is asserted at import time by
validate_library(), so a silently broken SMARTS cannot reach the manuscript.
"""
from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


@dataclass(frozen=True)
class Alert:
    name: str
    smarts: str
    source: str
    rationale: str
    positive_control: str
    negative_control: str = "CCCCCC"


ALERTS: list[Alert] = [
    # ---------- electrophiles / direct-acting reactives ----------
    # NOTE: relies on standardize.py's Normalizer, which converts neutral N(=O)=O
    # to the charge-separated form, so one pattern covers both. Matching the whole
    # group (not just the ring carbon) is required for bit-overlap scoring.
    Alert("nitroaromatic", "c[N+](=O)[O-]", "K",
          "nitroreduction to nitroso/hydroxylamine; classic mutagenicity toxicophore",
          "O=[N+]([O-])c1ccccc1"),
    Alert("aromatic_nitroso", "c[NX2]=O", "K",
          "direct DNA-reactive nitroso species", "O=Nc1ccccc1"),
    Alert("aromatic_amine", "[NX3;H2,H1;!$(NC=O);!$(NS(=O)=O);!$(N[N,O])]c", "K",
          "CYP/NAT bioactivation to nitrenium ion", "Nc1ccccc1"),
    Alert("aromatic_hydroxylamine", "[OX2H][NX3;H1]c", "K",
          "proximate mutagen from aryl-amine activation", "ONc1ccccc1"),
    Alert("epoxide", "[OX2r3]1[#6r3][#6r3]1", "B",
          "strained ring, alkylates nucleophilic DNA/protein sites", "C1CO1"),
    Alert("aziridine", "[NX3r3]1[#6r3][#6r3]1", "B",
          "strained N ring, direct alkylator", "C1CN1"),
    Alert("michael_acceptor", "[CX3]=[CX3][CX3]=[OX1,SX1]", "B",
          "conjugate addition to cysteine thiols / Keap1-Nrf2 stress response",
          "C=CC=O"),
    Alert("quinone_para", "O=C1C=CC(=O)C=C1", "K",
          "redox cycling, ROS generation, covalent adducts", "O=C1C=CC(=O)C=C1"),
    Alert("quinone_ortho", "O=C1C(=O)[#6]~[#6][#6]~[#6]1", "K",
          "ortho-quinone redox cycling", "O=C1C=Cc2ccccc2C1=O"),
    Alert("aldehyde", "[CX3H1](=O)[#6;!$([CX3]=[OX1])]", "B",
          "Schiff-base formation with lysine residues", "CCC=O"),
    Alert("isocyanate_isothiocyanate", "[NX2]=[CX2]=[OX1,SX1]", "B",
          "acylating agent, respiratory sensitiser", "O=C=Nc1ccccc1"),
    Alert("acyl_halide", "[CX3](=[OX1])[F,Cl,Br,I]", "B",
          "highly electrophilic acylating agent", "CC(=O)Cl"),
    Alert("nitrogen_mustard", "[Cl,Br,I]CC[NX3]CC[Cl,Br,I]", "K",
          "bifunctional alkylator, DNA cross-links", "ClCCN(CCCl)c1ccccc1"),
    Alert("alkyl_halide_reactive", "[CX4;H2,H3][Cl,Br,I]", "K",
          "SN2 alkylation of DNA bases", "BrCCCC"),
    Alert("sulfonate_ester", "[#6][SX4](=O)(=O)[OX2][CX4]", "K",
          "excellent leaving group, alkylating agent", "COS(=O)(=O)c1ccccc1"),
    Alert("azo_aromatic", "c[NX2]=[NX2]c", "K",
          "azo reduction releases aromatic amines", "c1ccccc1N=Nc1ccccc1"),
    Alert("hydrazine", "[NX3;!$(NC=O)][NX3;!$(NC=O)]", "K",
          "radical formation, carcinogenic", "NNc1ccccc1"),
    Alert("n_nitroso", "[NX3][NX2]=[OX1]", "K",
          "alpha-hydroxylation to alkyldiazonium, potent carcinogen", "CN(C)N=O"),
    Alert("thiol_free", "[SX2H][CX4,c]", "B",
          "disulfide exchange, promiscuous protein binding", "SCCO"),
    Alert("polyhalo_alkane", "[CX4]([F,Cl,Br,I])([F,Cl,Br,I])[F,Cl,Br,I]", "B",
          "reductive dehalogenation to radicals; hepatotoxicity", "ClC(Cl)(Cl)Cl"),

    # ---------- metabolic-activation / structural-class alerts ----------
    Alert("catechol", "[OX2H]c1ccccc1[OX2H]", "S",
          "oxidises to ortho-quinone; redox cycling", "Oc1ccccc1O"),
    Alert("hydroquinone", "[OX2H]c1ccc([OX2H])cc1", "S",
          "oxidises to para-quinone", "Oc1ccc(O)cc1"),
    Alert("furan_ring", "c1ccoc1", "S",
          "CYP epoxidation to reactive cis-enedial", "c1ccoc1"),
    Alert("thiophene_ring", "c1ccsc1", "S",
          "CYP S-oxidation to reactive thiophene-S-oxide", "c1ccsc1"),
    Alert("anilide", "[NX3;H1](C(=O)[#6])c", "S",
          "hydrolysis releases aromatic amine (paracetamol-type)", "CC(=O)Nc1ccccc1"),
    Alert("terminal_alkyne", "[CX2;H1]#[CX2]", "B",
          "mechanism-based CYP inactivation", "C#CCO"),
    Alert("coumarin", "O=c1ccc2ccccc2o1", "S",
          "CYP2A6 epoxidation, hepatotoxicity", "O=c1ccc2ccccc2o1"),

    # ---------- AhR-relevant classes (NR-AhR task) ----------
    Alert("dibenzodioxin", "c1ccc2Oc3ccccc3Oc2c1", "A",
          "dioxin core; canonical high-affinity AhR ligand",
          "Clc1cc2Oc3cc(Cl)c(Cl)cc3Oc2cc1Cl"),
    Alert("dibenzofuran", "c1ccc2c(c1)oc1ccccc12", "A",
          "planar tricyclic AhR ligand scaffold", "c1ccc2c(c1)oc1ccccc12"),
    Alert("biphenyl", "c1ccc(-c2ccccc2)cc1", "A",
          "PCB/PBB core; coplanar congeners bind AhR",
          "Clc1ccc(-c2ccc(Cl)cc2Cl)c(Cl)c1"),
    Alert("flavone_core", "O=c1cc(-c2ccccc2)oc2ccccc12", "A",
          "flavonoid AhR agonist/antagonist (beta-naphthoflavone)",
          "O=c1cc(-c2ccccc2)oc2ccccc12"),
    Alert("indole_core", "c1ccc2[nH]ccc2c1", "A",
          "indole-derived endogenous AhR ligands (FICZ, ITE)", "c1ccc2[nH]ccc2c1"),
    Alert("azobenzene_planar", "c1ccc(/N=N/c2ccccc2)cc1", "A",
          "planar azo dye, AhR activation", "c1ccc(/N=N/c2ccccc2)cc1"),
]

_COMPILED = {a.name: Chem.MolFromSmarts(a.smarts) for a in ALERTS}


def validate_library() -> None:
    """Fail loudly at import if any SMARTS is malformed or misses its control."""
    problems = []
    for a in ALERTS:
        patt = _COMPILED[a.name]
        if patt is None:
            problems.append(f"{a.name}: SMARTS failed to compile")
            continue
        pos = Chem.MolFromSmiles(a.positive_control)
        neg = Chem.MolFromSmiles(a.negative_control)
        if pos is None:
            problems.append(f"{a.name}: positive control unparseable")
        elif not pos.HasSubstructMatch(patt):
            problems.append(f"{a.name}: positive control NOT matched")
        if neg is not None and neg.HasSubstructMatch(patt):
            problems.append(f"{a.name}: negative control wrongly matched")
    if problems:
        raise AssertionError("Alert library validation failed:\n  " + "\n  ".join(problems))


def match_alerts(mol: Chem.Mol) -> dict[str, tuple[tuple[int, ...], ...]]:
    """name -> tuple of matching atom-index tuples (empty names omitted)."""
    out = {}
    for a in ALERTS:
        patt = _COMPILED[a.name]
        if patt is None:
            continue
        m = mol.GetSubstructMatches(patt)
        if m:
            out[a.name] = m
    return out


def alert_matrix(mols: list[Chem.Mol]):
    """Binary (n_mols, n_alerts) membership matrix + alert names."""
    import numpy as np
    names = [a.name for a in ALERTS]
    X = np.zeros((len(mols), len(names)), dtype=np.uint8)
    for i, m in enumerate(mols):
        hits = match_alerts(m)
        for j, n in enumerate(names):
            X[i, j] = 1 if n in hits else 0
    return X, names


def n_fused_aromatic_rings(mol: Chem.Mol) -> int:
    """Largest fused aromatic ring system size - the key AhR planarity proxy."""
    ri = mol.GetRingInfo()
    arom = [set(r) for r in ri.AtomRings()
            if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    if not arom:
        return 0
    parent = list(range(len(arom)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i in range(len(arom)):
        for j in range(i + 1, len(arom)):
            if arom[i] & arom[j]:
                parent[find(i)] = find(j)
    from collections import Counter
    return max(Counter(find(i) for i in range(len(arom))).values())


validate_library()
