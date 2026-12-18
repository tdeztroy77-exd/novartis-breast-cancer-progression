"""Domain-shift cross-validation on the training data.

Train has only one study type (STUDYTYPE = 2), so trial performance cannot be
measured directly. This module builds pseudo study types inside train by
clustering the features. Each cluster is treated as the target domain:

  * the model is trained on the other rows only,
  * the target rows' features (never labels) feed the domain classifier weights
    and the feature-stability filter,
  * Harrell's C-index is computed on the target rows.

Four variants are compared per pseudo-domain: base, weights, stable features,
and weights + stable features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .domain import domain_weights, feature_stability
from .evaluate import harrell_c
from .model import fit_cox, predict_risk


def make_pseudo_domains(X: pd.DataFrame, n_domains: int = 4, seed: int = 42, n_pcs: int = 10):
    """Cluster rows into pseudo study types. Returns (labels, info)."""
    Xn = X.apply(pd.to_numeric, errors="coerce")
    keep = [c for c in Xn.columns if Xn[c].nunique(dropna=False) > 1]
    Xn = Xn[keep]
    med = Xn.median().fillna(0.0)
    Z = StandardScaler().fit_transform(Xn.fillna(med).fillna(0.0))
    n_pcs = int(min(n_pcs, Z.shape[1], max(Z.shape[0] - 1, 1)))
    P = PCA(n_components=n_pcs, random_state=seed).fit_transform(Z)
    km = KMeans(n_clusters=n_domains, n_init=10, random_state=seed).fit(P)
    labels = km.labels_.astype(int)
    sizes = pd.Series(labels).value_counts().sort_index().to_dict()
    info = {
        "n_features": len(keep),
        "n_pcs": n_pcs,
        "sizes": {int(k): int(v) for k, v in sizes.items()},
    }
    return labels, info


def domain_shift_cv(
    X: pd.DataFrame,
    time,
    event,
    *,
    penalizer: float = 0.1,
    n_domains: int = 4,
    seed: int = 42,
    verbose: bool = True,
    domains=None,
    fit_options=None,
    existing: pd.DataFrame | None = None,
    existing_diagnostics: pd.DataFrame | None = None,
):
    """Run the pseudo-domain CV. Returns (results DataFrame, summary DataFrame, info).

    Pass `domains` to run only some pseudo-domains, and `existing` /
    `existing_diagnostics` (from an earlier partial run) to reuse finished rows.
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    labels, dom_info = make_pseudo_domains(X, n_domains=n_domains, seed=seed)
    if verbose:
        print(f"Pseudo-domains: {dom_info['sizes']}  (features used: {dom_info['n_features']}, PCs: {dom_info['n_pcs']})")

    rows = existing.to_dict("records") if existing is not None and len(existing) else []
    diagnostics = (
        existing_diagnostics.to_dict("records")
        if existing_diagnostics is not None and len(existing_diagnostics)
        else []
    )
    done = {(int(r["domain"]), str(r["variant"])) for r in rows}
    diag_done = {int(r["domain"]) for r in diagnostics}
    all_domains = sorted(set(int(v) for v in labels))
    targets = [d for d in all_domains if d in set(int(v) for v in domains)] if domains is not None else all_domains
    for d in targets:
        tgt = np.where(labels == d)[0]
        src = np.where(labels != d)[0]
        Xs, Xt = X.iloc[src], X.iloc[tgt]
        ts, es = time[src], event[src]
        tt, et = time[tgt], event[tgt]
        plans = [
            ("base", list(X.columns), "weights"),
            ("weights", list(X.columns), "weights"),
            ("stable", None, None),
            ("weights+stable", None, "weights"),
        ]
        if all((d, name) in done for name, _, _ in plans):
            continue
        weights, winfo = domain_weights(Xs, Xt, seed=seed)
        mask, sinfo = feature_stability(Xs, Xt)
        stable_cols = [c for c in X.columns if c in mask.index and bool(mask[c])]
        if not stable_cols:
            stable_cols = list(X.columns)
        if d not in diag_done:
            diagnostics.append(
                {
                    "domain": int(d),
                    "n_target": int(len(tgt)),
                    "events_target": int(et.sum()),
                    "domain_auc": winfo.get("domain_auc"),
                    "weight_ess": winfo.get("weight_ess"),
                    "weight_max": winfo.get("weight_max"),
                    "weights_status": winfo.get("status"),
                    "stable_kept": len(stable_cols),
                    "stable_total": int(X.shape[1]),
                    "stability_status": sinfo.get("status"),
                }
            )
        plans = [
            ("base", list(X.columns), None),
            ("weights", list(X.columns), weights),
            ("stable", stable_cols, None),
            ("weights+stable", stable_cols, weights),
        ]
        if verbose:
            print(
                f"\nDomain {d}: target n={len(tgt)} events={int(et.sum())}  "
                f"domain AUC={winfo.get('domain_auc')}  weights={winfo.get('status')}  "
                f"stable features={len(stable_cols)}/{X.shape[1]} ({sinfo.get('status')})"
            )
        for name, cols, w in plans:
            if (d, name) in done:
                continue
            pre, model = fit_cox(Xs[cols], ts, es, penalizer=penalizer, weights=w, fit_options=fit_options)
            risk = predict_risk(pre, model, Xt[cols])
            c = harrell_c(tt, et, risk)
            rows.append({"domain": int(d), "variant": name, "n_target": int(len(tgt)), "c_index": float(c)})
            if verbose:
                print(f"  {name:15s} C-index = {c:.4f}")

    results = pd.DataFrame(rows)
    results = results.sort_values(["domain", "variant"]).reset_index(drop=True)
    summary = results.pivot_table(index="variant", columns="domain", values="c_index", aggfunc="mean")
    order = ["base", "weights", "stable", "weights+stable"]
    summary = summary.reindex([v for v in order if v in summary.index])
    summary["mean"] = summary.mean(axis=1)
    summary["gain_vs_base"] = summary["mean"] - float(summary.loc["base", "mean"]) if "base" in summary.index else np.nan
    info = {"domains": dom_info, "diagnostics": pd.DataFrame(diagnostics)}
    return results, summary, info
