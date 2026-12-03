"""
baseline_gbm.py - supervised LightGBM (attack vs benign) under leave-one-out.

Run:
  python -m v2.baseline_gbm --quick
  python -m v2.baseline_gbm --level category --views flow                  # flow-only
  python -m v2.baseline_gbm --level category --views flow window           # + host windows
  python -m v2.baseline_gbm --level category --views flow window --balance # + equal category weights
  python -m v2.baseline_gbm --level category --drop none                   # keep fingerprint (shortcut repro)
  python -m v2.baseline_gbm --views window --only src_uhosts_600 src_n_600  # host-profile-only control
  python -m v2.baseline_gbm --views flow --balance --host-disjoint          # held-out hosts removed from training
  python -m v2.baseline_gbm --views flow --balance --split hostbenign       # val/test benign from different hosts

Defaults: seed 42, fingerprint features dropped (config.DEFAULT_DROP).

--balance  gives every training attack category the same total weight. Without it
           DoS (~95% of attack flows) dominates and the model becomes a DoS detector.

Outputs (in results/):
  <name>.csv              one row per (held-out unit, seed)
  <name>_importance.csv   top features by gain for every fold
  scores/<name>/<unit>_s<seed>.npz   per-flow test scores + thresholds (for diag_by_source)
"""
import argparse
import os
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from v2 import config as C
from v2 import lofo

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")
TOP_K_IMPORTANCE = 15


def sample_weights(idx, y, cat, balance):
    w = np.ones(len(idx), dtype=np.float64)
    if not balance:
        return w
    atk = y[idx] == 1
    cats = cat[idx]
    present = np.unique(cats[atk])
    n_atk = atk.sum()
    for c in present:
        m = atk & (cats == c)
        w[m] = n_atk / (len(present) * m.sum())
    return w


def train(X, y, cat, tr, va, seed, balance):
    rng = np.random.default_rng(seed)
    ben = tr[y[tr] == 0]
    if len(ben) > C.TRAIN_BENIGN_CAP:
        ben = rng.choice(ben, C.TRAIN_BENIGN_CAP, replace=False)
    tr_idx = np.sort(np.r_[ben, tr[y[tr] == 1]])
    clf = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        importance_type="gain", random_state=seed, verbose=-1,
        # reproducibility: identical results across machines / sessions / core counts
        deterministic=True, force_row_wise=True, n_jobs=C.N_THREADS)
    clf.fit(X[tr_idx], y[tr_idx], sample_weight=sample_weights(tr_idx, y, cat, balance),
            eval_set=[(X[va], y[va])], eval_sample_weight=[sample_weights(va, y, cat, balance)],
            eval_metric="binary_logloss", callbacks=[lgb.early_stopping(30, verbose=False)])
    return clf


def build_matrix(df, views, drop, only=None):
    feats, removed = lofo.select_features(lofo.load_flows_features(), drop)
    blocks, names = [], []
    if "flow" in views:
        blocks.append(df[feats].to_numpy(dtype=np.float32))
        names += feats
    if "window" in views:
        from v2.stage2_windows import load_windows
        win, wnames = load_windows()
        if len(win) != len(df):
            raise SystemExit("windows.parquet does not match flows.parquet - rerun stage2_windows")
        blocks.append(win[wnames].to_numpy(dtype=np.float32))
        names += wnames
    X = np.hstack(blocks)
    if only:
        missing = [f for f in only if f not in names]
        if missing:
            raise SystemExit(f"--only features not found: {missing}")
        keep = [names.index(f) for f in only]
        X, names = X[:, keep], list(only)
    return X, names, removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["category", "family"], default="category")
    ap.add_argument("--views", nargs="+", choices=["flow", "window"], default=["flow"])
    ap.add_argument("--balance", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=[42])
    ap.add_argument("--drop", nargs="*", default=None,
                    help="feature groups to drop (default: config.DEFAULT_DROP; 'none' keeps all)")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these feature names (controls)")
    ap.add_argument("--tag", default="", help="suffix for the output name")
    ap.add_argument("--split", choices=list(C.SPLIT_MODES), default="tuple")
    ap.add_argument("--host-disjoint", action="store_true",
                    help="remove every flow of the held-out unit's source hosts from training")
    ap.add_argument("--quick", action="store_true", help="first 2 held-out units only")
    args = ap.parse_args()

    drop = C.DEFAULT_DROP if args.drop is None else ([] if args.drop == ["none"] else args.drop)
    units = lofo.heldout_units(args.level)
    if args.quick:
        units = units[:2]

    df, _ = lofo.load_flows()
    X, features, removed = build_matrix(df, args.views, drop, args.only)
    name = ("gbm_" + "+".join(args.views) + "_" + args.level + ("_bal" if args.balance else "")
            + ("_keepfp" if not drop else "") + (f"_only{len(args.only)}" if args.only else "")
            + lofo.variant_suffix(args.split, args.host_disjoint)
            + (f"_{args.tag}" if args.tag else "") + ("_quick" if args.quick else ""))
    print(f"[{name}] level={args.level} views={args.views} balance={args.balance} seeds={args.seeds} "
          f"split={args.split} host_disjoint={args.host_disjoint}")
    print(f"[{name}] {len(features)} features | dropped groups {drop}: {removed}")

    y = (df["family"].astype(str).to_numpy() != "BENIGN").astype(np.int8)
    cat = df["category"].astype(str).to_numpy()
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    out_csv = os.path.join(C.RESULTS_DIR, f"{name}.csv")
    imp_csv = os.path.join(C.RESULTS_DIR, f"{name}_importance.csv")

    rows, imps = [], []
    for seed in args.seeds:
        for unit in units:
            t0 = time.time()
            ix = lofo.fold_indices(df, unit, seed, args.level, args.split, args.host_disjoint)
            if args.host_disjoint and seed == args.seeds[0]:
                print(f"   held out {unit}: training excludes all flows from {len(ix['blocked_hosts'])} "
                      f"source host(s) {ix['blocked_hosts'][:5]}")
            if (y[ix["train"]] == 1).sum() == 0:
                print(f"   WARNING {unit}: no attack flows left for training - fold skipped")
                continue
            clf = train(X, y, cat, ix["train"], ix["val"], seed, args.balance)
            p = lambda idx: clf.predict_proba(X[idx])[:, 1]
            s_val, s_ben, s_ho = p(ix["val_benign"]), p(ix["test_benign"]), p(ix["test_heldout"])
            s_known = p(ix["test_known_attack"])
            row = lofo.evaluate_fold(name, unit, seed, s_val, s_ben, s_ho, s_known, args.level)
            lofo.save_fold_scores(lofo.score_path(name, unit, seed), ix, s_val, s_ben, s_ho, s_known,
                                  lofo.thresholds_from_benign(s_val))
            row["trees"] = int(clf.best_iteration_ or clf.n_estimators)
            row["secs"] = round(time.time() - t0, 1)
            rows.append(row)

            gain = pd.Series(clf.booster_.feature_importance("gain"), index=features)
            gain = (gain / gain.sum()).sort_values(ascending=False).head(TOP_K_IMPORTANCE)
            for rank, (feat, share) in enumerate(gain.items(), 1):
                imps.append({"heldout": unit, "seed": seed, "rank": rank, "feature": feat,
                             "gain_share": round(float(share), 4)})
            top3 = ", ".join(f"{f} {v:.0%}" for f, v in gain.head(3).items())

            print(f"seed {seed:>3} | held out {unit:<18s} n={row['n_heldout']:>7,d} | "
                  f"recall@0.1/1/5% {row['recall@0.1%']:.3f}/{row['recall@1%']:.3f}/{row['recall@5%']:.3f} | "
                  f"fpr@1% {row['fpr@1%']:.4f} | PR-AUC {row['pr_auc']:.3f} (chance {row['pr_chance']:.4f}) | "
                  f"{row['secs']}s | top: {top3}")
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            pd.DataFrame(imps).to_csv(imp_csv, index=False)

    lofo.print_summary(rows)
    print(f"\nsaved -> {out_csv}\n         {imp_csv}")


if __name__ == "__main__":
    main()
