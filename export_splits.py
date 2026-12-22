"""Export the exact scaffold-split indices used in the paper, for every endpoint and seed.

Reproduces the splits generated inside run_ensemble_optuna.py (seeds 0..n-1,
random_scaffold_split at 80/10/10, degenerate splits rejected by check_split).
"""
from pathlib import Path
import sys, json, argparse
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H / "src"))
from splits import random_scaffold_split, check_split, murcko_scaffold

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--out", default="data/splits")
a = ap.parse_args()

out = H / a.out; out.mkdir(parents=True, exist_ok=True)
manifest = {}
for f in sorted((H / "data/clean").glob("*.csv")):
    task = f.stem
    if task == "tox21_multitask":
        continue
    d = pd.read_csv(f)
    smi = d["std_smiles"].tolist()
    labelcols = [c for c in d.columns if c in ("label", "CT_TOX", "FDA_APPROVED")]
    manifest[task] = {"n_compounds": len(d),
                      "n_scaffolds": len({murcko_scaffold(s) for s in smi}),
                      "labels": labelcols, "seeds": {}}
    for seed in range(a.seeds):
        tr, va, te = random_scaffold_split(smi, 0.8, 0.1, 0.1, seed=seed)
        rec = {"n_train": int(len(tr)), "n_valid": int(len(va)), "n_test": int(len(te))}
        bad = []
        for lc in labelcols:
            Y = d[lc].values
            m = ~pd.isna(Y)
            problems = check_split(np.where(m, Y, 0).astype(int), tr, va, te, min_actives=5)
            if problems:
                bad.append({lc: problems})
        rec["rejected"] = bool(bad)
        if bad:
            rec["reasons"] = bad
        np.savez_compressed(out / f"{task}_seed{seed}.npz", train=tr, valid=va, test=te)
        # scaffold leakage check, recorded so a reader can verify it rather than trust it
        s_tr = {murcko_scaffold(smi[i]) for i in tr}
        s_te = {murcko_scaffold(smi[i]) for i in te}
        rec["shared_scaffolds_train_test"] = len(s_tr & s_te)
        manifest[task]["seeds"][seed] = rec
    print(f"{task:18s} n={len(d):5d} " +
          " ".join(f"s{k}:{v['n_train']}/{v['n_valid']}/{v['n_test']}"
                   f"{'(rejected)' if v['rejected'] else ''}"
                   for k, v in manifest[task]["seeds"].items()))

json.dump(manifest, open(out / "manifest.json", "w"), indent=1)
tot_shared = sum(s["shared_scaffolds_train_test"]
                 for t in manifest.values() for s in t["seeds"].values())
print(f"\nwrote {len(list(out.glob('*.npz')))} split files to {a.out}/")
print(f"scaffolds shared between train and test, summed over every split: {tot_shared}")
