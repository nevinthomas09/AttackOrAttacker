"""
tier3_matched.py - H6: is the host-disjoint collapse attack-data loss or the attacker shortcut?  (+ F5)

Run:  python -m v2.tier3_matched --model gbm  [--seeds ...]
      python -m v2.tier3_matched --model mlp  [--seeds ...]
      python -m v2.tier3_matched --model gbm --f5      # F5: Bot fold, only the Bot hosts' benign flows removed

H6 control (DECISIONS_TIER3.md): standard folds (attacker host present) whose training attack flows are cut, by
seeded uniform sampling, to exactly the host-disjoint fold's training attack count; validation attacks are cut by
the same fraction; benign is unchanged. Evaluated on the standard test sets.
  gbm -> GBM-flow (balanced), as in Tier 1          -> results/gbm_flow_category_bal_matched.csv
  mlp -> reference MLP (cross-entropy), as in Tier 2 -> results/mlp_ref_category_matched.csv
Training attack counts per fold and category -> results/tier3/train_attack_counts_<model>.csv
F5: for the Bot fold, remove from training only the BENIGN flows of the Bot hosts (attacks unchanged).
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from v2 import config as C
from v2 import lofo
from v2.baseline_gbm import build_matrix, train as train_gbm

T3 = os.path.join(C.RESULTS_DIR, "tier3")


def subsample(tr, va, y, n_target, rng):
    atk_tr, atk_va = tr[y[tr] == 1], va[y[va] == 1]
    n = min(n_target, len(atk_tr))
    keep_tr = np.sort(rng.choice(atk_tr, n, replace=False)) if n < len(atk_tr) else atk_tr
    frac = n / max(len(atk_tr), 1)
    n_va = int(round(frac * len(atk_va)))
    keep_va = np.sort(rng.choice(atk_va, n_va, replace=False)) if n_va < len(atk_va) else atk_va
    return np.sort(np.r_[tr[y[tr] == 0], keep_tr]), np.sort(np.r_[va[y[va] == 0], keep_va])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["gbm", "mlp"], required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--f5", action="store_true")
    args = ap.parse_args()
    seeds = args.seeds or C.SEEDS
    df, _ = lofo.load_flows()
    views = ["flow"] if args.model == "gbm" else ["flow", "window"]
    X, names, _ = build_matrix(df, views, C.DEFAULT_DROP)
    y = (df["family"].astype(str).to_numpy() != "BENIGN").astype(np.int8)
    cat = df["category"].astype(str).to_numpy()
    src = df["src_ip"].astype(str).to_numpy()
    units = ["Bot"] if args.f5 else lofo.heldout_units("category")
    if args.f5 and args.model != "gbm":
        raise SystemExit("F5 is defined for the GBM only")
    name = ("gbm_flow_category_bal" if args.model == "gbm" else "mlp_ref_category") + \
           ("_botbenign" if args.f5 else "_matched")
    if args.model == "mlp":
        import torch
        from v2.stage3_autoencoder import fit_scaler, transform
        from v2.tier2_mlp import TRAIN_BENIGN_CAP, predict, train_mode
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[tier3] {name} | seeds {seeds} | units {units}")
    rows, counts = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed + 333)
        for unit in units:
            t0 = time.time()
            ix_std = lofo.fold_indices(df, unit, seed, "category", "tuple", False)
            ix_hd = lofo.fold_indices(df, unit, seed, "category", "tuple", True)
            tr, va = ix_std["train"], ix_std["val"]
            if args.f5:
                hosts = ix_hd["blocked_hosts"]
                drop = (y == 0) & np.isin(src, hosts)
                tr, va = tr[~drop[tr]], va[~drop[va]]
                note = f"removed {int(drop[ix_std['train']].sum()):,} benign training flows of {len(hosts)} Bot hosts"
            else:
                n_hd = int((y[ix_hd["train"]] == 1).sum())
                tr, va = subsample(tr, va, y, n_hd, rng)
                note = f"train attacks: standard {int((y[ix_std['train']] == 1).sum()):,} -> matched {int((y[tr] == 1).sum()):,} (host-disjoint {n_hd:,})"
                for setting, idx in (("standard", ix_std["train"]), ("host_disjoint", ix_hd["train"]), ("matched", tr)):
                    vc = pd.Series(cat[idx][y[idx] == 1]).value_counts()
                    counts.append({"seed": seed, "heldout": unit, "setting": setting,
                                   "train_attack_flows": int(vc.sum()), **{f"n_{k}": int(v) for k, v in vc.items()}})
            if (y[tr] == 1).sum() == 0:
                print(f"   {unit}: no training attacks - skipped")
                continue
            if args.model == "gbm":
                clf = train_gbm(X, y, cat, tr, va, seed, True)
                p = lambda idx: clf.predict_proba(X[idx])[:, 1]
                s_val, s_ben = p(ix_std["val_benign"]), p(ix_std["test_benign"])
                s_ho, s_kn = p(ix_std["test_heldout"]), p(ix_std["test_known_attack"])
            else:
                ben_tr = tr[y[tr] == 0]
                if len(ben_tr) > TRAIN_BENIGN_CAP:
                    keep_b = np.sort(rng.choice(ben_tr, TRAIN_BENIGN_CAP, replace=False))
                    tr = np.sort(np.r_[keep_b, tr[y[tr] == 1]])
                    ben_tr = keep_b
                med, scale = fit_scaler(X[ben_tr])
                Z = transform(X, med, scale)
                model, _ = train_mode("ref", Z, y, cat, tr, va, seed, device)
                s_val = predict(model, Z, ix_std["val_benign"], device)
                s_ben = predict(model, Z, ix_std["test_benign"], device)
                s_ho = predict(model, Z, ix_std["test_heldout"], device)
                s_kn = predict(model, Z, ix_std["test_known_attack"], device)
                del Z
            row = lofo.evaluate_fold(name, unit, seed, s_val, s_ben, s_ho, s_kn, "category")
            lofo.save_fold_scores(lofo.score_path(name, unit, seed), ix_std, s_val, s_ben, s_ho, s_kn,
                                  lofo.thresholds_from_benign(s_val))
            rows.append(row)
            print(f"seed {seed:>4} | held out {unit:<11s} recall@1% {row['recall@1%']:.3f} | fpr {row['fpr@1%']:.4f} | "
                  f"{note} | {time.time() - t0:.0f}s")
    os.makedirs(T3, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(C.RESULTS_DIR, f"{name}.csv"), index=False)
    if counts:
        cdf = pd.DataFrame(counts).fillna(0)
        cdf.to_csv(os.path.join(T3, f"train_attack_counts_{args.model}.csv"), index=False)
        print("\n[tier3] training attack flows per fold (mean over seeds):")
        print(cdf.groupby(["heldout", "setting"]).mean(numeric_only=True).drop(columns="seed").round(0).to_string())
    lofo.print_summary(rows)


if __name__ == "__main__":
    main()
