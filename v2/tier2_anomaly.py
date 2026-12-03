"""
tier2_anomaly.py - H4: standard label-free anomaly detectors as baselines for the autoencoder.

Run:  python -m v2.tier2_anomaly --model iforest [--host-disjoint] [--seeds ...]
      python -m v2.tier2_anomaly --model ocsvm   [--host-disjoint]

Both use flow + window features (101), are fitted on training BENIGN only, and are evaluated with the
common protocol (category-level leave-one-out, 1% FPR threshold from validation benign).
  iforest: sklearn IsolationForest, default hyperparameters, fitted on <= 500k training-benign flows.
  ocsvm  : sklearn OneClassSVM (rbf, gamma='scale', nu=0.01 as in Hindy et al.), fitted on a seeded
           20k training-benign subsample after robust scaling (see DECISIONS_TIER2.md, amendment 1).
Score = negative decision function (higher = more anomalous).
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from v2 import config as C
from v2 import lofo
from v2.baseline_gbm import build_matrix
from v2.stage3_autoencoder import fit_scaler, transform


def fit_score(kind, X, ben_tr, need, seed):
    rng = np.random.default_rng(seed)
    if kind == "iforest":
        from sklearn.ensemble import IsolationForest
        fit_idx = ben_tr if len(ben_tr) <= 500_000 else np.sort(rng.choice(ben_tr, 500_000, replace=False))
        m = IsolationForest(random_state=seed, n_jobs=C.N_THREADS).fit(X[fit_idx])
        return -m.score_samples(X[need])
    from sklearn.svm import OneClassSVM
    fit_idx = np.sort(rng.choice(ben_tr, min(20_000, len(ben_tr)), replace=False))
    med, scale = fit_scaler(X[fit_idx])
    m = OneClassSVM(kernel="rbf", gamma="scale", nu=0.01).fit(transform(X[fit_idx], med, scale))
    out = np.empty(len(need))
    for i in range(0, len(need), 200_000):
        out[i:i + 200_000] = -m.decision_function(transform(X[need[i:i + 200_000]], med, scale))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["iforest", "ocsvm"], required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--host-disjoint", action="store_true")
    args = ap.parse_args()
    seeds = args.seeds or C.SEEDS
    df, _ = lofo.load_flows()
    X, names, _ = build_matrix(df, ["flow", "window"], C.DEFAULT_DROP)
    fam = df["family"].astype(str).to_numpy()
    el = df["eligible"].to_numpy()
    units = lofo.heldout_units("category")
    name = f"{args.model}_category" + lofo.variant_suffix("tuple", args.host_disjoint)
    print(f"[tier2] {name} | {len(names)} features | seeds {seeds}")
    rows = []
    for seed in seeds:
        sp = df[f"split_s{seed}"].to_numpy()
        score = None
        for unit in units:
            t0 = time.time()
            ix = lofo.fold_indices(df, unit, seed, "category", "tuple", args.host_disjoint)
            if score is None or args.host_disjoint:
                ben_tr = ix["train"][fam[ix["train"]] == "BENIGN"]
                need = np.flatnonzero(el & ((sp != 0) | (fam != "BENIGN")))
                score = np.full(len(df), np.nan)
                score[need] = fit_score(args.model, X, ben_tr, need, seed)
            s_val, s_ben = score[ix["val_benign"]], score[ix["test_benign"]]
            s_ho, s_kn = score[ix["test_heldout"]], score[ix["test_known_attack"]]
            row = lofo.evaluate_fold(name, unit, seed, s_val, s_ben, s_ho, s_kn, "category")
            lofo.save_fold_scores(lofo.score_path(name, unit, seed), ix, s_val, s_ben, s_ho, s_kn,
                                  lofo.thresholds_from_benign(s_val))
            rows.append(row)
            print(f"seed {seed:>4} | held out {unit:<11s} recall@1% {row['recall@1%']:.3f} | "
                  f"fpr@1% {row['fpr@1%']:.4f} | {time.time() - t0:.0f}s")
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(C.RESULTS_DIR, f"{name}.csv"), index=False)
    lofo.print_summary(rows)


if __name__ == "__main__":
    main()
