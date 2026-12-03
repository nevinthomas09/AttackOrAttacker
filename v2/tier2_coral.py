"""
tier2_coral.py - H5: can domain adaptation make the supervised detector transfer to 2018?

Run:  python -m v2.tier2_coral --seeds 42 7 13 101 2024
Needs: 2017 Stage 1/2 outputs and transfer2018 prepare outputs.

Scenario B (2017 training without category C, tested on 2018's C), GBM on flow + window features.
Both systems use the same input space: signed log1p + robust scaling fitted on 2017 training benign.
  gbm_fw_ref   : GBM trained on 2017 features as they are
  gbm_fw_coral : GBM trained on 2017 features aligned to 2018 by CORAL (Sun et al., 2016):
                 z' = (z - mu_s) C_s^(-1/2) C_t^(1/2) + mu_t, with C_t, mu_t from the 2018 BENIGN
                 calibration half only (no 2018 attack data is used).
Thresholds: 99th percentile of the 2018 benign calibration half; metrics on the untouched test half.
"""
import argparse
import os

import numpy as np
import pandas as pd

from v2 import config as C
from v2 import lofo
from v2.baseline_gbm import build_matrix, train
from v2.stage3_autoencoder import fit_scaler, transform
from v2.transfer2018 import BEACON18, FLOWS18, WIN18, _metrics


def msqrt(M, inv=False):
    w, V = np.linalg.eigh(M)
    w = np.clip(w, 1e-6, None)
    return (V * (w ** (-0.5 if inv else 0.5))) @ V.T


def sanity(seed, X17, y17, cat17, el17, df17, X18, cal, ben, el18, cat18, cats):
    """F3 (DECISIONS_TIER3.md): (a) identity CORAL must reproduce the unaligned model;
    (b) score diagnostics on 2018 for the reference and CORAL models."""
    sp = df17[f"split_s{seed}"].to_numpy()
    rng = np.random.default_rng(seed)
    tr_b = np.flatnonzero(el17 & (y17 == 0) & (sp == 0))
    med, scale = fit_scaler(X17[rng.choice(tr_b, min(500_000, len(tr_b)), replace=False)])
    Z17, Z18 = transform(X17, med, scale), transform(X18, med, scale)
    c = cats[0]
    keep = el17 & (cat17 != c)
    tr, va = np.flatnonzero(keep & (sp == 0)), np.flatnonzero(keep & (sp == 1))
    s_idx = rng.choice(tr, min(200_000, len(tr)), replace=False)
    mu, Cm = Z17[s_idx].mean(0), np.cov(Z17[s_idx], rowvar=False) + np.eye(Z17.shape[1])
    A = msqrt(Cm, inv=True) @ msqrt(Cm)
    Zid = ((Z17 - mu) @ A + mu).astype(np.float32)
    feat_dev = float(np.abs(Zid - Z17).max())
    s_ref = train(Z17, y17, cat17, tr, va, seed, False).predict_proba(Z18)[:, 1]
    s_id = train(Zid, y17, cat17, tr, va, seed, False).predict_proba(Z18)[:, 1]
    ho_c = np.flatnonzero(el18 & (cat18 == c))
    met = {}
    for nm, sc in (("ref", s_ref), ("id", s_id)):
        t1 = float(np.quantile(sc[cal], 0.99, method="higher"))
        met[nm] = (float((sc[ho_c] > t1).mean()), float((sc[ben] > t1).mean()))
    d_rec, d_fpr = abs(met["ref"][0] - met["id"][0]), abs(met["ref"][1] - met["id"][1])
    rows = [{"check": "(a) identity CORAL", "category": c, "max_feature_change": feat_dev,
             "max_score_change": float(np.abs(s_ref - s_id).max()),
             "recall_ref": met["ref"][0], "recall_identity": met["id"][0], "fpr_ref": met["ref"][1], "fpr_identity": met["id"][1],
             "passes": bool(feat_dev < 1e-5 and d_rec <= 0.02 and d_fpr <= 0.002)}]
    c_idx = rng.choice(cal, min(200_000, len(cal)), replace=False)
    mu_t, C_t = Z18[c_idx].mean(0), np.cov(Z18[c_idx], rowvar=False) + np.eye(Z18.shape[1])
    A2 = msqrt(Cm, inv=True) @ msqrt(C_t)
    Zal = ((Z17 - mu) @ A2 + mu_t).astype(np.float32)
    s_al = train(Zal, y17, cat17, tr, va, seed, False).predict_proba(Z18)[:, 1]
    ho = np.flatnonzero(el18 & (cat18 == c))
    for nm, sc in (("reference", s_ref), ("coral", s_al)):
        t1 = float(np.quantile(sc[cal], 0.99, method="higher"))
        rows.append({"check": f"(b) diagnostics {nm}", "category": c,
                     "distinct_scores_benign_cal": int(np.unique(sc[cal]).size),
                     "distinct_scores_heldout": int(np.unique(sc[ho]).size),
                     "share_benign_cal_at_threshold": float((sc[cal] == t1).mean()),
                     "share_heldout_at_threshold": float((sc[ho] == t1).mean()),
                     "heldout_score_median": float(np.median(sc[ho])), "benign_score_median": float(np.median(sc[cal]))})
    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(C.RESULTS_DIR, "tier3"), exist_ok=True)
    out.to_csv(os.path.join(C.RESULTS_DIR, "tier3", "coral_sanity.csv"), index=False)
    pd.set_option("display.width", 220)
    print(out.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--sanity", action="store_true", help="Tier 3 F3: identity check + score diagnostics")
    args = ap.parse_args()
    seeds = args.seeds or C.SEEDS
    df17, _ = lofo.load_flows()
    X17, nw, _ = build_matrix(df17, ["flow", "window"], C.DEFAULT_DROP)
    y17 = (df17["family"].astype(str).to_numpy() != "BENIGN").astype(np.int8)
    cat17 = df17["category"].astype(str).to_numpy()
    el17 = df17["eligible"].to_numpy()
    df18 = pd.read_parquet(FLOWS18)
    win18 = pd.read_parquet(WIN18)
    nf = [c for c in nw if c in df18.columns]
    X18 = np.hstack([df18[nf].to_numpy(np.float32), win18[[c for c in nw if c not in nf]].to_numpy(np.float32)])
    fam18 = df18["family"].astype(str).to_numpy()
    cat18 = df18["category"].astype(str).to_numpy()
    el18 = df18["eligible"].to_numpy()
    half = df18["benign_half"].astype(str).to_numpy()
    cal = np.flatnonzero(el18 & (fam18 == "BENIGN") & (half == "calib"))
    ben = np.flatnonzero(el18 & (fam18 == "BENIGN") & (half == "test"))
    cats = [c for c in lofo.heldout_units("category") if (el18 & (cat18 == c)).sum() >= C.MIN_FAMILY_N]
    if args.sanity:
        return sanity(seeds[0], X17, y17, cat17, el17, df17, X18, cal, ben, el18, cat18, cats)
    rows = []
    for seed in seeds:
        sp = df17[f"split_s{seed}"].to_numpy()
        rng = np.random.default_rng(seed)
        tr_b = np.flatnonzero(el17 & (y17 == 0) & (sp == 0))
        med, scale = fit_scaler(X17[rng.choice(tr_b, min(500_000, len(tr_b)), replace=False)])
        Z17, Z18 = transform(X17, med, scale), transform(X18, med, scale)
        c_idx = rng.choice(cal, min(200_000, len(cal)), replace=False)
        mu_t, C_t = Z18[c_idx].mean(0), np.cov(Z18[c_idx], rowvar=False) + np.eye(Z18.shape[1])
        for c in cats:
            keep = el17 & (cat17 != c)
            tr, va = np.flatnonzero(keep & (sp == 0)), np.flatnonzero(keep & (sp == 1))
            s_idx = rng.choice(tr, min(200_000, len(tr)), replace=False)
            mu_s, C_s = Z17[s_idx].mean(0), np.cov(Z17[s_idx], rowvar=False) + np.eye(Z17.shape[1])
            A = msqrt(C_s, inv=True) @ msqrt(C_t)
            Zal = ((Z17 - mu_s) @ A + mu_t).astype(np.float32)
            ho = np.flatnonzero(el18 & (cat18 == c))
            for system, Ztrain in (("gbm_fw_ref", Z17), ("gbm_fw_coral", Zal)):
                clf = train(Ztrain, y17, cat17, tr, va, seed, False)
                s = clf.predict_proba(Z18)[:, 1]
                r, _ = _metrics(s[cal], s[ben], s[ho])
                r.update({"scenario": "B", "system": system, "category": c, "seed": seed, "n": int(len(ho))})
                rows.append(r)
                print(f"seed {seed:>4} | 2018 {c:<11s} | {system:<13s} recall@1% {r['recall@1%']:.3f} "
                      f"fpr@1% {r['fpr@1%']:.4f}")
            del Zal
    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(C.RESULTS_DIR, "tier2"), exist_ok=True)
    out.to_csv(os.path.join(C.RESULTS_DIR, "tier2", "transfer2018_coral.csv"), index=False)
    print(out.pivot_table(index="system", columns="category", values="recall@1%").round(3).to_string())


if __name__ == "__main__":
    main()
