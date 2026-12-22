"""
Statistical enrichment of ECFP bits and structural alerts in the active class.

Why this matters for the manuscript: a SHAP bar chart shows what the MODEL used.
It does not show whether what the model used is real toxicology. Enrichment testing
on held-out data does. The headline claim becomes falsifiable:

    "the features the model relies on are significantly enriched in known
     toxicophores, and that enrichment holds on scaffolds never seen in training"

All tests are two-sided Fisher exact with Benjamini-Hochberg FDR control. Discovery
is done on TRAIN; confirmation is reported on TEST, so the enrichment is not
circular.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def enrichment_table(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    min_support: int = 10,
    laplace: float = 0.5,
) -> pd.DataFrame:
    """
    Per-feature 2x2 enrichment of a binary feature in the positive class.

    min_support guards against the classic failure of reporting a 'toxicophore'
    that occurs in three molecules. Odds ratios use a Haldane-Anscombe correction
    so zero cells give finite, reportable values.
    """
    mask = ~np.isnan(y)
    Xb = (np.asarray(X)[mask] > 0).astype(np.int8)
    yb = np.asarray(y)[mask].astype(np.int8)
    n_pos, n_neg = int(yb.sum()), int((1 - yb).sum())

    rows = []
    for j, name in enumerate(feature_names):
        f = Xb[:, j]
        support = int(f.sum())
        if support < min_support or support == len(f):
            continue
        a = int(((f == 1) & (yb == 1)).sum())   # feature +, active
        b = int(((f == 1) & (yb == 0)).sum())   # feature +, inactive
        c = n_pos - a                           # feature -, active
        d = n_neg - b                           # feature -, inactive
        orr = ((a + laplace) * (d + laplace)) / ((b + laplace) * (c + laplace))
        _, p = fisher_exact([[a, b], [c, d]], alternative="two-sided")
        rows.append({
            "feature": name, "index": j, "support": support,
            "n_active_with": a, "n_inactive_with": b,
            "precision": a / support,
            "base_rate": n_pos / len(yb),
            "odds_ratio": orr, "log2_or": np.log2(orr), "p_value": p,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["q_value"] = benjamini_hochberg(df["p_value"].values)
    df["enriched"] = (df["q_value"] < 0.05) & (df["odds_ratio"] > 1)
    df["depleted"] = (df["q_value"] < 0.05) & (df["odds_ratio"] < 1)
    return df.sort_values("p_value").reset_index(drop=True)


def shap_vs_enrichment(
    shap_importance: dict[str, float],
    enrich: pd.DataFrame,
) -> dict:
    """
    Does the model's own feature ranking agree with independent toxicological
    enrichment? This is the key sanity statistic for the interpretability claim.
    """
    sub = enrich[enrich["feature"].isin(shap_importance)].copy()
    if len(sub) < 5:
        return {"n": len(sub), "spearman_rho": float("nan"), "p_value": float("nan")}
    sub["shap"] = sub["feature"].map(shap_importance)
    rho, p = spearmanr(sub["shap"].abs(), sub["log2_or"].abs())
    return {"n": int(len(sub)), "spearman_rho": float(rho), "p_value": float(p)}


def confirm_on_test(
    enrich_train: pd.DataFrame,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    top_k: int = 25,
    min_support: int = 5,
) -> pd.DataFrame:
    """Re-test the top-k TRAIN-discovered features on TEST. Non-circular confirmation."""
    top = enrich_train[enrich_train["enriched"]].head(top_k)["feature"].tolist()
    te = enrichment_table(X_test, y_test, feature_names, min_support=min_support)
    te = te[te["feature"].isin(top)][
        ["feature", "support", "odds_ratio", "p_value", "q_value"]
    ].rename(columns=lambda c: c if c == "feature" else f"test_{c}")
    merged = enrich_train[enrich_train["feature"].isin(top)][
        ["feature", "support", "odds_ratio", "q_value"]
    ].rename(columns=lambda c: c if c == "feature" else f"train_{c}")
    out = merged.merge(te, on="feature", how="left")
    out["replicated"] = (out["test_odds_ratio"] > 1) & (out["test_p_value"] < 0.05)
    return out
