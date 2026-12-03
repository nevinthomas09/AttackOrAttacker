"""
tier4_gbm_rules.py - H10: does the same rule knowledge help a GBM under host-disjoint training?

Run:  python -m v2.tier4_gbm_rules [--seeds ...]
Needs: Stage 1/2/2b outputs and stage4 rules v1c truths (rules_v1c_final_s<seed>.parquet).

Comparator (DECISIONS_TIER4.md, H10): GBM-flow+window, host-disjoint, i.e.
    python -m v2.baseline_gbm --level category --views flow window --host-disjoint
with identical LightGBM settings, benign cap (same draw), validation set and early stopping.
The ONLY change is that the rule-region points S_R of tier2_mlp are appended to the training
set, labelled Attack:
  S_R  = capped training flows whose calibrated v1c rule truth is >= 0.99 (any label, as in
         tier2_mlp) plus 5,000 synthetic flows per rule (training-benign flows whose window
         features in R's predicates are moved to R's extreme region; tier2_mlp's own function).
  weight: the S_R points of all five rules together carry --weight x the total sample weight
         of the original training rows, split equally across the rules. This is the GBM analogue
         of tier2_mlp's augment loss  CE + 1.0 * mean_R BCE(S_R, 1)  (fixed in advance: 1.0).
The held-out category never enters training; validation and thresholds are unchanged.
Output: results/gbm_flow+window_category_hd_rules.csv and scores/ (for incident_report).
"""
import argparse
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from v2 import config as C
from v2 import lofo
from v2.baseline_gbm import build_matrix, sample_weights
from v2.stage4_rules import RULE_SETS, STAGE4_DIR
from v2.tier2_mlp import synthetic_rule_points

SYNTH_SEED_OFFSET = 4004          # synthetic draws use their own generator, so the benign cap matches baseline_gbm


def make_classifier(seed):
    """Identical to baseline_gbm.train."""
    return lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        importance_type="gain", random_state=seed, verbose=-1,
        deterministic=True, force_row_wise=True, n_jobs=C.N_THREADS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--weight", type=float, default=1.0,
                    help="total S_R weight relative to the training rows (default 1.0 = the setting fixed in advance)")
    args = ap.parse_args()
    seeds = args.seeds or C.SEEDS

    df, _ = lofo.load_flows()
    X, names, removed = build_matrix(df, ["flow", "window"], C.DEFAULT_DROP)
    y = (df["family"].astype(str).to_numpy() != "BENIGN").astype(np.int8)
    cat = df["category"].astype(str).to_numpy()
    rules = RULE_SETS["v1c"]
    units = lofo.heldout_units("category")
    name = "gbm_flow+window_category_hd_rules" + (f"_w{args.weight:g}" if args.weight != 1.0 else "")
    print(f"[tier4] {name} | {len(names)} features (dropped {removed}) | seeds {seeds} | rules {list(rules)}")

    rows = []
    for seed in seeds:
        path = os.path.join(STAGE4_DIR, f"rules_v1c_final_s{seed}.parquet")
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}: run stage4_rules --version v1c --seeds {seed} first")
        R = pd.read_parquet(path)[list(rules)].to_numpy()
        for unit in units:
            t0 = time.time()
            ix = lofo.fold_indices(df, unit, seed, "category", "tuple", True)
            tr, va = ix["train"], ix["val"]
            if (y[tr] == 1).sum() == 0:
                print(f"   WARNING {unit}: no attack flows left for training - fold skipped")
                continue
            # benign cap: the same draw as baseline_gbm.train
            rng = np.random.default_rng(seed)
            ben = tr[y[tr] == 0]
            if len(ben) > C.TRAIN_BENIGN_CAP:
                ben = rng.choice(ben, C.TRAIN_BENIGN_CAP, replace=False)
            tr_idx = np.sort(np.r_[ben, tr[y[tr] == 1]])
            w_base = sample_weights(tr_idx, y, cat, False)

            # rule-region points in raw feature space, as in tier2_mlp
            ben_sorted = np.sort(ben)
            ref_vals = {pr[1]: X[ben_sorted, names.index(pr[1])] for pl in rules.values() for pr in pl}
            synth = synthetic_rule_points(X, names, ben_sorted, rules, ref_vals,
                                          np.random.default_rng(seed + SYNTH_SEED_OFFSET))
            per_rule = args.weight * w_base.sum() / len(rules)
            blocks, wts = [X[tr_idx]], [w_base]
            n_real_ben = n_real_atk = n_synth = 0
            for j, r in enumerate(rules):
                real = tr_idx[R[tr_idx, j] >= 0.99]
                pts = np.vstack([X[real], synth[r]]) if len(real) else synth[r]
                blocks.append(pts.astype(np.float32))
                wts.append(np.full(len(pts), per_rule / len(pts)))
                n_real_ben += int((y[real] == 0).sum())
                n_real_atk += int((y[real] == 1).sum())
                n_synth += len(synth[r])
            Xa = np.vstack(blocks)
            ya = np.r_[y[tr_idx], np.ones(len(Xa) - len(tr_idx), np.int8)]
            wa = np.concatenate(wts)

            clf = make_classifier(seed)
            clf.fit(Xa, ya, sample_weight=wa,
                    eval_set=[(X[va], y[va])], eval_sample_weight=[sample_weights(va, y, cat, False)],
                    eval_metric="binary_logloss", callbacks=[lgb.early_stopping(30, verbose=False)])
            del Xa
            p = lambda idx: clf.predict_proba(X[idx])[:, 1]
            s_val, s_ben, s_ho = p(ix["val_benign"]), p(ix["test_benign"]), p(ix["test_heldout"])
            s_kn = p(ix["test_known_attack"])
            row = lofo.evaluate_fold(name, unit, seed, s_val, s_ben, s_ho, s_kn, "category")
            lofo.save_fold_scores(lofo.score_path(name, unit, seed), ix, s_val, s_ben, s_ho, s_kn,
                                  lofo.thresholds_from_benign(s_val))
            row.update({"trees": int(clf.best_iteration_ or clf.n_estimators), "secs": round(time.time() - t0, 1),
                        "sr_real_benign": n_real_ben, "sr_real_attack": n_real_atk, "sr_synth": n_synth})
            rows.append(row)
            print(f"seed {seed:>4} | held out {unit:<11s} recall@0.1/1% {row['recall@0.1%']:.3f}/{row['recall@1%']:.3f} | "
                  f"fpr@1% {row['fpr@1%']:.4f} | S_R real benign {n_real_ben:,} attack {n_real_atk:,} synth {n_synth:,} | "
                  f"{row['secs']}s")
            pd.DataFrame(rows).to_csv(os.path.join(C.RESULTS_DIR, f"{name}.csv"), index=False)

    lofo.print_summary(rows)
    print(f"\nsaved -> {os.path.join(C.RESULTS_DIR, name + '.csv')}")


if __name__ == "__main__":
    main()
