#!/usr/bin/env python3
"""
Step 1 driver: substructure-level interpretability on a scaffold-split task.

Runs with NO arguments: defaults point at data/clean/nr-ahr.csv next to this
script, so Spyder's Run button (or %runfile ... --wdir) works directly.

Outputs (results/, figures/):
    <task>_bit_chemistry.csv      every important bit -> fragment, alert, stats
    <task>_alert_enrichment.csv   structural-alert level enrichment, train & test
    <task>_shap_vs_enrichment.txt the agreement statistic
    <task>_bits.html              the replacement for the old SHAP bar chart
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from alerts import ALERTS, alert_matrix, match_alerts, n_fused_aromatic_rings
from decode import decode_bits, bit_alert_overlap
from enrichment import enrichment_table, shap_vs_enrichment, confirm_on_test
from features import ECFPFeaturizer, mols_from_smiles
from splits import scaffold_split, split_diagnostics
from standardize import standardize_dataset
from viz import bit_panel_figure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data/clean/nr-ahr.csv"))
    ap.add_argument("--task", default="label")
    ap.add_argument("--n-bits", type=int, default=2048)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smiles-col", default="std_smiles",
                    help="Use std_smiles when pointing at a cleaned file")
    ap.add_argument("--name", default="nr-ahr",
                    help="Output file prefix (defaults to --task)")
    args, _unknown = ap.parse_known_args()
    name = args.name or args.task

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    t0 = time.time()

    raw = pd.read_csv(args.data)
    META = {"smiles", "std_smiles", "mol_id", "inchikey", "scaffold"}
    label_cols = [c for c in raw.columns if c not in META]
    df, rep = standardize_dataset(raw, args.smiles_col, label_cols)
    print(f"[standardize] {json.dumps(rep.as_dict())}")

    df = df[df[args.task].notna()].reset_index(drop=True)
    y = df[args.task].values.astype(float)
    smiles = df["std_smiles"].tolist()
    print(f"[task {args.task}] n={len(df)}  actives={int(y.sum())} "
          f"({y.mean()*100:.1f}%)  inactives={int((1-y).sum())}")

    tr, va, te = scaffold_split(smiles, 0.8, 0.1, 0.1)
    diag = split_diagnostics(smiles, tr, te)
    print(f"[scaffold split] {json.dumps(diag)}")

    mols = mols_from_smiles(smiles)
    fp = ECFPFeaturizer(args.radius, args.n_bits)
    X, bitinfos = fp.transform(mols)
    print(f"[ecfp] {X.shape}  density={X.mean():.4f}")

    fit_idx = np.concatenate([tr, va])
    model = LGBMClassifier(
        n_estimators=600, learning_rate=0.05, num_leaves=48, min_child_samples=20,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
        class_weight="balanced", random_state=args.seed, n_jobs=2, verbose=-1,
    ).fit(X[fit_idx], y[fit_idx])

    p = model.predict_proba(X[te])[:, 1]
    auc, aupr = roc_auc_score(y[te], p), average_precision_score(y[te], p)
    print(f"[scaffold-split test] ROC-AUC={auc:.4f}  AUPR={aupr:.4f}")

    # ---- SHAP on the training portion ----
    expl = shap.TreeExplainer(model)
    sub = np.random.default_rng(args.seed).choice(fit_idx, min(1500, len(fit_idx)), replace=False)
    sv = expl.shap_values(X[sub])
    if isinstance(sv, list):
        sv = sv[1]
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    top_bits = [int(b) for b in order[: args.top_k]]
    shap_imp = {f"FP_{int(b)}": float(mean_abs[b]) for b in order[: args.n_bits]}

    # ---- decode + enrich ----
    dec = decode_bits(smiles, mols, bitinfos, set(top_bits))
    enr_tr = enrichment_table(X[fit_idx], y[fit_idx], fp.names, min_support=10)
    enr_map = enr_tr.set_index("feature").to_dict("index")

    alert_names_by_bit = {}
    for b in top_bits:
        best, best_ov = None, 0.0
        for a in ALERTS:
            ov = bit_alert_overlap([mols[i] for i in fit_idx],
                                   [bitinfos[i] for i in fit_idx], b, a.name)
            if ov == ov and ov > best_ov:
                best, best_ov = a.name, ov
        alert_names_by_bit[b] = (best, best_ov) if best_ov >= 0.5 else (None, best_ov)

    rows, records = [], []
    for b in top_bits:
        key = f"FP_{b}"
        e = enr_map.get(key, {})
        chem = dec.get(b)
        alert, ov = alert_names_by_bit[b]
        rows.append({
            "bit": b, "fragment": chem.consensus_fragment if chem else "",
            "n_colliding_fragments": chem.n_colliding_fragments if chem else 0,
            "bit_purity": chem.purity if chem else float("nan"),
            "matched_alert": alert or "", "alert_overlap": ov,
            "support": e.get("support", 0), "precision": e.get("precision", float("nan")),
            "odds_ratio": e.get("odds_ratio", float("nan")),
            "q_value": e.get("q_value", float("nan")),
            "mean_abs_shap": float(mean_abs[b]),
        })
        if chem and chem.example:
            ex_smi, _, _ = chem.example
            i = smiles.index(ex_smi)
            records.append({
                "bit": b, "mol": mols[i], "bitinfo": bitinfos[i],
                "fragment": chem.consensus_fragment, "alert": alert,
                "support": int(e.get("support", 0)),
                "odds_ratio": float(e.get("odds_ratio", float("nan"))),
                "q_value": float(e.get("q_value", float("nan"))),
                "shap": float(mean_abs[b]), "purity": chem.purity,
            })

    bits_df = pd.DataFrame(rows)
    bits_df.to_csv(HERE / f"results/{name}_bit_chemistry.csv", index=False)

    # ---- alert-level enrichment, train-discovered / test-confirmed ----
    A, anames = alert_matrix(mols)
    fused = np.array([n_fused_aromatic_rings(m) for m in mols])
    A = np.column_stack([A, (fused >= 3).astype(np.uint8)])
    anames = anames + ["fused_aromatic_rings>=3"]
    ea_tr = enrichment_table(A[fit_idx], y[fit_idx], anames, min_support=10)
    ea_conf = confirm_on_test(ea_tr, A[te], y[te], anames, top_k=25, min_support=3)
    ea_tr.to_csv(HERE / f"results/{name}_alert_enrichment.csv", index=False)
    ea_conf.to_csv(HERE / f"results/{name}_alert_replication.csv", index=False)

    agree = shap_vs_enrichment(shap_imp, enr_tr)
    with open(HERE / f"results/{name}_shap_vs_enrichment.txt", "w") as f:
        f.write(json.dumps({"split_diagnostics": diag, "test_roc_auc": auc,
                            "test_aupr": aupr, "shap_vs_enrichment": agree}, indent=2))

    html = bit_panel_figure(
        records,
        title=f"Decoded ECFP bits driving {name} predictions",
        subtitle=(f"Bemis-Murcko scaffold split; {diag['frac_test_scaffolds_unseen']*100:.0f}% of "
                  f"test scaffolds unseen in training. Each panel shows the circular atom "
                  f"environment that sets the bit, its consensus fragment, the matched "
                  f"structural alert, and Fisher-exact enrichment in the active class "
                  f"(BH-FDR corrected)."),
    )
    (HERE / f"figures/{name}_bits.html").write_text(html)

    print(f"\n[top bits]\n{bits_df.head(args.top_k).to_string(index=False)}")
    print(f"\n[alert enrichment, train]\n{ea_tr.head(12)[['feature','support','precision','odds_ratio','q_value','enriched']].to_string(index=False)}")
    print(f"\n[replication on unseen scaffolds]\n{ea_conf.head(12).to_string(index=False)}")
    print(f"\n[shap vs enrichment agreement] {agree}")
    print(f"\ndone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
