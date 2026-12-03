"""
stage4_rules.py - the symbolic channel: frozen behaviour rules in fuzzy logic.

Run:  python -m v2.stage4_rules --version v1      # original frozen rules (tie fix only)
      python -m v2.stage4_rules --version v1c     # v1 + per-rule calibration
      python -m v2.stage4_rules --version v2      # v1c, Beacon replaced by Beacon2 (POST-HOC)
      add --seeds 42 7 13 for more seeds

ABLATION LADDER (each step changes ONE thing)
  v1   original frozen rules, only the tie-breaking bug fixed
  v1c  v1 + per-rule calibration: each rule's truth is re-expressed as its benign
       percentile before the max, so every rule's alerts are equally rare on normal
       traffic and a loose rule cannot crowd out a strict one. Label-free.
  v2   v1c with Beacon replaced by Beacon2 (POST-HOC)

RULE SETS
  v1 (frozen before any rule result was seen), written from MITRE ATT&CK:
      Scan      (T1046)  many distinct ports AND mostly distinct ports AND mostly failed
      BruteForce(T1110)  many repeats of one conversation AND similar-sized attempts
                         AND that conversation dominates the host's activity
      Beacon    (T1071)  conversation repeated >= 5 times in 10 min AND regular gaps
      Flood     (T1498/T1499)  very high flow rate AND concentrated on one conversation
      FanIn     (T1498)  many distinct sources hitting one host AND high arrival rate
  v2 = v1c with Beacon REPLACED by Beacon2.  POST-HOC: written after v1's Beacon
  fired on no Bot flow.
      Beacon2   repeated >= 5 times AND regular gaps AND same-sized payloads
                AND a service very few hosts contact
      This is the standard beacon-detection recipe (timing + size regularity +
      destination rarity), not a threshold fitted to this data, but it was chosen
      after seeing a failure, so it must be reported as post-hoc and confirmed on
      another dataset with the rule unchanged.

GROUNDING (no thresholds are tuned)
  high(f)(x) = benign percentile of x (share of TRAIN-BENIGN flows below x, ties half)
  low(f)(x)  = 1 - benign percentile of x
  low_valid  = like low, but false when the feature is undefined (-1)
  gate_ge    = crisp x >= k, part of the rule's definition
  AND = min (Goedel t-norm); rules OR-ed with max; the firing rule is the explanation.

TIE-BREAKING (v1 fix)
  Min over mostly-zero features puts thousands of flows on identical scores. With a
  strict "score > threshold" test the channel ran at 0.01% FPR instead of 1%. Ties are
  now broken at random (standard randomized conformal tie-breaking): flows on the same
  plateau are ordered by coin flip, so a rule gets NO credit for flows it cannot tell
  apart from benign. The final score is the rank of (rule score, random key).
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from v2 import config as C
from v2 import lofo
from v2.stage2_windows import load_windows

STAGE4_DIR = os.path.join(C.WORK_DIR, "stage4")
REF_SAMPLE = 500_000

# ------------------------------------------------------------------ FROZEN RULE SETS
RULES_V1 = {
    "Scan":       [("high", "src_uports_60"), ("high", "src_portratio_60"), ("high", "src_fail_60")],
    "BruteForce": [("high", "pair_n_600"), ("low", "src_lbytes_std_60"), ("high", "pair_frac_600")],
    "Beacon":     [("gate_ge", "pair_n_600", 5), ("low_valid", "pair_iat_cv_600")],
    "Flood":      [("high", "src_n_60"), ("high", "pair_frac_600")],
    "FanIn":      [("high", "dst_usrc_60"), ("high", "dst_n_60")],
}
# v2: Beacon is REPLACED by Beacon2. Keeping both is pointless: under AND = min a rule
# with more conjuncts can never score above the looser one, so max() would always pick
# Beacon, which fires on popular benign pollers.
RULES_V2 = {k: v for k, v in RULES_V1.items() if k != "Beacon"}
RULES_V2["Beacon2"] = [("gate_ge", "pair_n_600", 5), ("low_valid", "pair_iat_cv_600"),
                       ("low_valid", "pair_lbytes_std_600"), ("low", "svc_usrc_24h")]
RULE_SETS = {"v1": RULES_V1, "v1c": RULES_V1, "v2": RULES_V2}
CALIBRATED = {"v1c", "v2"}
RULE_TEXT = {
    "Scan": "host probed many distinct ports, mostly without a reply",
    "BruteForce": "host repeated one conversation many times with near-identical sizes",
    "Beacon": "host contacts the same service at regular intervals",
    "Flood": "host opened flows at an extreme rate, concentrated on one target",
    "FanIn": "many sources converged on one destination at a high rate",
    "Beacon2": "host contacts a rarely-used service at regular intervals with same-sized payloads",
}


def benign_percentile(ref_sorted, x):
    """Mid-rank percentile of x within the benign reference (ties count half)."""
    lo = np.searchsorted(ref_sorted, x, side="left")
    hi = np.searchsorted(ref_sorted, x, side="right")
    return (lo + hi) / (2.0 * len(ref_sorted))


def predicate_truth(pred, feats, ref_idx):
    kind, name = pred[0], pred[1]
    x = feats[name].to_numpy(dtype=np.float64)
    if kind == "gate_ge":
        return (x >= pred[2]).astype(np.float64)
    ref = x[ref_idx]
    if kind == "low_valid":
        ref = np.sort(ref[ref >= 0])
        return np.where(x >= 0, 1.0 - benign_percentile(ref, x), 0.0)
    p = benign_percentile(np.sort(ref), x)
    return p if kind == "high" else 1.0 - p


def rule_truths(rules, feats, ref_idx):
    truths, preds = {}, {}
    for rule, plist in rules.items():
        vals = [predicate_truth(p, feats, ref_idx) for p in plist]
        truths[rule] = np.minimum.reduce(vals)
        preds[rule] = vals
    return pd.DataFrame(truths), preds


def rank_score_with_random_ties(raw, seed):
    """Order by raw score; break exact ties with a random key. Returns ranks 0..n-1
    (exactly representable in float32, so saving to npz cannot re-create ties)."""
    key = np.random.default_rng(seed + 1_000_003).random(len(raw))
    order = np.lexsort((key, raw))
    rank = np.empty(len(raw), dtype=np.float64)
    rank[order] = np.arange(len(raw), dtype=np.float64)
    return rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=list(RULE_SETS), default="v1")
    ap.add_argument("--level", choices=["category", "family"], default="category")
    ap.add_argument("--seeds", type=int, nargs="*", default=[42])
    args = ap.parse_args()
    rules = RULE_SETS[args.version]
    os.makedirs(STAGE4_DIR, exist_ok=True)
    os.makedirs(C.RESULTS_DIR, exist_ok=True)

    df, _ = lofo.load_flows(columns=["family", "category", "eligible", "dst_port", "proto"] +
                            [f"split_s{s}" for s in C.SEEDS])
    feats, _ = load_windows()
    if any(p[1] in ("pair_lbytes_std_600", "svc_usrc_24h") for pl in rules.values() for p in pl):
        from v2.stage2b_beacon import load_beacon
        extra = load_beacon()
        if len(extra) != len(feats):
            raise SystemExit("beacon_features.parquet does not match - rerun stage2b_beacon")
        feats = pd.concat([feats, extra], axis=1)

    fam = df["family"].astype(str).to_numpy()
    cat = df["category"].astype(str).to_numpy()
    el = df["eligible"].to_numpy()
    name = f"rules_{args.version}_{args.level}"
    units = lofo.heldout_units(args.level)
    print(f"[stage4] rule set {args.version}: {list(rules)}"
          + (" | per-rule calibration ON" if args.version in CALIBRATED else "")
          + ("   (Beacon2 is POST-HOC)" if args.version == "v2" else ""))

    rows, firing, benign_fp, pred_diag = [], [], [], []
    for seed in args.seeds:
        t0 = time.time()
        sp = df[f"split_s{seed}"].to_numpy()
        ref = np.flatnonzero(el & (fam == "BENIGN") & (sp == 0))
        rng = np.random.default_rng(seed)
        if len(ref) > REF_SAMPLE:
            ref = np.sort(rng.choice(ref, REF_SAMPLE, replace=False))
        truth, preds = rule_truths(rules, feats, ref)
        truth.astype(np.float32).to_parquet(
            os.path.join(STAGE4_DIR, f"rules_{args.version}_truth_s{seed}.parquet"), index=False)
        T = truth.to_numpy()
        if args.version in CALIBRATED:
            T = np.stack([benign_percentile(np.sort(T[ref, j]), T[:, j]) for j in range(T.shape[1])], axis=1)
        pd.DataFrame(T, columns=list(rules)).astype(np.float32).to_parquet(
            os.path.join(STAGE4_DIR, f"rules_{args.version}_final_s{seed}.parquet"), index=False)
        raw = T.max(axis=1)
        top_rule = np.array(list(rules))[T.argmax(axis=1)]
        score = rank_score_with_random_ties(raw, seed)
        print(f"[stage4] seed {seed}: truths on {len(truth):,} flows ({time.time() - t0:.0f}s)")

        vb = np.flatnonzero(el & (fam == "BENIGN") & (sp == 1))
        t1 = lofo.thresholds_from_benign(score[vb])[C.PRIMARY_FPR]
        alert = score > t1

        # which rule raised alerts, per true category
        for c in sorted(set(cat)):
            m = el & (cat == c) & ((sp == 2) if c == "BENIGN" else True)
            if not m.any():
                continue
            r = {"seed": seed, "category": c, "flows": int(m.sum()),
                 "alert_rate@1%": round(float(alert[m].mean()), 4)}
            for rule in rules:
                r[f"fired_by_{rule}"] = round(float((alert & (top_rule == rule))[m].mean()), 4)
            firing.append(r)

        # benign false alarms: which rule, which service (explains the FPR budget)
        mb = el & (fam == "BENIGN") & (sp == 2) & alert
        if mb.any():
            fp = pd.DataFrame({"rule": top_rule[mb], "dst_port": df["dst_port"].to_numpy()[mb],
                               "proto": df["proto"].to_numpy()[mb]})
            top = fp.value_counts().head(12).reset_index(name="benign_alerts")
            top.insert(0, "seed", seed)
            benign_fp.append(top)

        # per-predicate evidence for each rule: share of a category's flows where the
        # predicate is "extreme" (truth > 0.99). Shows WHICH part of a rule carries it.
        for rule, vals in preds.items():
            for c in sorted(set(cat)):
                m = el & (cat == c) & ((sp == 2) if c == "BENIGN" else True)
                if not m.any():
                    continue
                d = {"seed": seed, "rule": rule, "category": c}
                for p, v in zip(rules[rule], vals):
                    d[f"{p[0]}:{p[1]}"] = round(float((v[m] > 0.99).mean()), 4)
                pred_diag.append(d)

        for unit in units:
            ix = lofo.fold_indices(df, unit, seed, args.level)
            s_val, s_ben = score[ix["val_benign"]], score[ix["test_benign"]]
            s_ho, s_known = score[ix["test_heldout"]], score[ix["test_known_attack"]]
            row = lofo.evaluate_fold(name, unit, seed, s_val, s_ben, s_ho, s_known, args.level)
            lofo.save_fold_scores(lofo.score_path(name, unit, seed), ix, s_val, s_ben, s_ho, s_known,
                                  lofo.thresholds_from_benign(s_val))
            rows.append(row)
            print(f"seed {seed:>3} | held out {unit:<18s} n={row['n_heldout']:>7,d} | "
                  f"recall@0.1/1/5% {row['recall@0.1%']:.3f}/{row['recall@1%']:.3f}/{row['recall@5%']:.3f} | "
                  f"fpr@1% {row['fpr@1%']:.4f} | PR-AUC {row['pr_auc']:.3f} (chance {row['pr_chance']:.4f})")

    pd.DataFrame(rows).to_csv(os.path.join(C.RESULTS_DIR, f"{name}.csv"), index=False)
    fdf = pd.DataFrame(firing)
    fdf.to_csv(os.path.join(C.RESULTS_DIR, f"{name}_firing.csv"), index=False)
    pdf = pd.DataFrame(pred_diag)
    pdf.to_csv(os.path.join(C.RESULTS_DIR, f"{name}_predicates.csv"), index=False)
    bdf = pd.concat(benign_fp, ignore_index=True) if benign_fp else pd.DataFrame()
    bdf.to_csv(os.path.join(C.RESULTS_DIR, f"{name}_benign_alerts.csv"), index=False)

    lofo.print_summary(rows)
    pd.set_option("display.width", 220)
    print("\n[stage4] which rule raised the alert, per true category (share of flows, 1% FPR):")
    print(fdf.drop(columns=["seed"]).to_string(index=False))
    print("\n[stage4] benign false alarms by rule and service (test benign, 1% FPR):")
    print(bdf.drop(columns=["seed"]).to_string(index=False) if len(bdf) else "   none")
    focus = [r for r in ("Beacon", "Beacon2") if r in rules]
    print(f"\n[stage4] predicate evidence for {focus} (share of flows with truth > 0.99):")
    print(pdf[pdf["rule"].isin(focus)].drop(columns=["seed"]).dropna(axis=1, how="all").to_string(index=False))
    print("\n[stage4] rule meanings:")
    for r in rules:
        print(f"   {r:<10s} {RULE_TEXT[r]}")
    print(f"\nsaved -> {os.path.join(C.RESULTS_DIR, name + '.csv')}")


if __name__ == "__main__":
    main()
