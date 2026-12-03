"""
stage5_explain.py - symbolic explanations for every alert raised by the fused detector.

Run:  python -m v2.stage5_explain                          # fuse_all + rules v1c, seed 42
      python -m v2.stage5_explain --seeds 42 7 13
      python -m v2.stage5_explain --detector fuse_all --rules v1c

Division of labour:
  DETECTION   = the fused detector (fuse_all: GBM flow + GBM flow+window + autoencoder)
  EXPLANATION = the frozen behaviour rules, attached to each alert AFTER detection.
                The rules never change which flows alert, so explanations cannot
                inflate any detection metric.

For every alert (held-out attack flows AND benign false alarms at the 1% FPR threshold):
  * rule-level reason, if the best rule's calibrated truth >= REASON_LEVEL (its evidence
    is rarer than 99% of normal traffic): the rule, its meaning, and each predicate's
    raw value next to the benign 99th percentile;
  * otherwise "novel behaviour, no known pattern" plus the 3 features that deviate most
    from normal traffic (two-sided benign percentile). Label-free.

Metrics (EXPECTED mapping fixed before running; Web and Bot have no v1c rule by design):
  coverage     share of alerts that receive a rule-level reason
  correctness  share of rule-explained held-out alerts whose rule matches EXPECTED
  benign FP    which rules / services explain the false alarms
Outputs: results/explain_<detector>_<rules>_coverage.csv, ..._benign.csv, ..._examples.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from v2 import config as C
from v2 import lofo
from v2.baseline_gbm import build_matrix
from v2.stage4_rules import RULE_SETS, RULE_TEXT, STAGE4_DIR, benign_percentile

REASON_LEVEL = 0.99
EXAMPLES_PER_CATEGORY = 15
EXPECTED = {"Scan": {"Scan"}, "DoS": {"Flood", "FanIn"}, "BruteForce": {"BruteForce"},
            "Bot": {"Beacon", "Beacon2"}, "Web": set()}


def predicate_text(pred, feats, ref, i):
    """One piece of evidence, with its honest strength: where the value sits in normal traffic."""
    kind, name = pred[0], pred[1]
    v = float(feats[name].iat[i])
    if kind == "gate_ge":
        return f"{name}={v:g} (rule requires >= {pred[2]})"
    col = feats[name].to_numpy()[ref]
    if kind == "low_valid":
        if v < 0:
            return f"{name} undefined (too few repeats)"
        col = col[col >= 0]
    p = benign_percentile(np.sort(col), np.array([v]))[0]
    if kind == "high":
        return f"{name}={v:.3g} (higher than {p * 100:.1f}% of normal)"
    return f"{name}={v:.3g} (lower than {(1 - p) * 100:.1f}% of normal)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="fuse_all")
    ap.add_argument("--rules", default="v1c", choices=list(RULE_SETS))
    ap.add_argument("--seeds", type=int, nargs="*", default=[42])
    args = ap.parse_args()
    rules = RULE_SETS[args.rules]
    tag = f"explain_{args.detector}_{args.rules}"

    df, _ = lofo.load_flows()
    X, names, _ = build_matrix(df, ["flow", "window"], C.DEFAULT_DROP)
    from v2.stage2_windows import load_windows
    feats, _ = load_windows()
    if any(p[1] in ("pair_lbytes_std_600", "svc_usrc_24h") for pl in rules.values() for p in pl):
        from v2.stage2b_beacon import load_beacon
        feats = pd.concat([feats, load_beacon()], axis=1)
    fam = df["family"].astype(str).to_numpy()
    cat = df["category"].astype(str).to_numpy()
    el = df["eligible"].to_numpy()
    rule_names = list(rules)

    cov_rows, ben_rows, ex_rows = [], [], []
    for seed in args.seeds:
        path = os.path.join(STAGE4_DIR, f"rules_{args.rules}_final_s{seed}.parquet")
        if not os.path.exists(path):
            raise SystemExit(f"missing {path} - run stage4_rules --version {args.rules} --seeds {seed}")
        R = pd.read_parquet(path)[rule_names].to_numpy()
        best = R.argmax(axis=1)
        best_val = R.max(axis=1)
        sp = df[f"split_s{seed}"].to_numpy()
        ref = np.flatnonzero(el & (fam == "BENIGN") & (sp == 0))
        ref = np.sort(np.random.default_rng(seed).choice(ref, min(200_000, len(ref)), replace=False))
        ref_sorted = np.sort(X[ref], axis=0)

        files = sorted(glob.glob(os.path.join(C.RESULTS_DIR, "scores", args.detector, f"*_s{seed}.npz")))
        if not files:
            raise SystemExit(f"no scores for {args.detector} seed {seed}")
        benign_done = False
        for f in files:
            z = np.load(f)
            t1 = float(z["thresholds"][list(z["fprs"]).index(C.PRIMARY_FPR)])
            unit = os.path.basename(f).rsplit("_s", 1)[0].replace("_", " ")
            groups = [("heldout", z["idx_heldout"][z["s_heldout"] > t1])]
            if not benign_done:                      # benign test set is the same in every fold
                groups.append(("benign_false_alarm", z["idx_test_benign"][z["s_test_benign"] > t1]))
                benign_done = True
            for kind, idx in groups:
                if len(idx) == 0:
                    continue
                explained = best_val[idx] >= REASON_LEVEL
                rule_of = np.where(explained, np.array(rule_names)[best[idx]], "novel")
                row = {"seed": seed, "heldout": unit if kind == "heldout" else "BENIGN",
                       "alerts": int(len(idx)), "coverage": round(float(explained.mean()), 4)}
                if kind == "heldout":
                    exp = EXPECTED.get(unit, set())
                    if explained.any():
                        row["correct_of_explained"] = round(float(np.isin(rule_of[explained], list(exp)).mean()), 4)
                    for r in rule_names + ["novel"]:
                        row[f"as_{r}"] = round(float((rule_of == r).mean()), 4)
                    cov_rows.append(row)
                else:
                    fp = pd.DataFrame({"reason": rule_of, "dst_port": df["dst_port"].to_numpy()[idx],
                                       "proto": df["proto"].to_numpy()[idx]})
                    top = fp.value_counts().head(15).reset_index(name="alerts")
                    top.insert(0, "seed", seed)
                    ben_rows.append(top)
                    cov_rows.append(row)

                # human-readable examples
                if seed == args.seeds[0]:
                    pick = np.random.default_rng(0).choice(len(idx), min(EXAMPLES_PER_CATEGORY, len(idx)),
                                                           replace=False)
                    for j in pick:
                        i = int(idx[j])
                        if rule_of[j] != "novel":
                            r = rule_of[j]
                            ev = "; ".join(predicate_text(p, feats, ref, i) for p in rules[r])
                            text = f"{r}: {RULE_TEXT[r]} | {ev}"
                        else:
                            pv = np.array([benign_percentile(ref_sorted[:, k], X[i:i + 1, k])[0]
                                           for k in range(X.shape[1])])
                            dev = np.abs(pv - 0.5) * 2
                            top3 = np.argsort(-dev)[:3]
                            text = "novel behaviour, no known pattern | most unusual: " + "; ".join(
                                f"{names[k]}={X[i, k]:.3g} ({'above' if pv[k] > 0.5 else 'below'} "
                                f"{max(pv[k], 1 - pv[k]) * 100:.2f}% of normal)" for k in top3)
                        ex_rows.append({"heldout": unit if kind == "heldout" else "BENIGN",
                                        "true_label": str(df["label"].iat[i]),
                                        "src_ip": df["src_ip"].iat[i], "dst_ip": df["dst_ip"].iat[i],
                                        "dst_port": int(df["dst_port"].iat[i]), "explanation": text})
        print(f"[stage5] seed {seed} done")

    cov = pd.DataFrame(cov_rows)
    ben = pd.concat(ben_rows, ignore_index=True) if ben_rows else pd.DataFrame()
    ex = pd.DataFrame(ex_rows)
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    cov.to_csv(os.path.join(C.RESULTS_DIR, f"{tag}_coverage.csv"), index=False)
    ben.to_csv(os.path.join(C.RESULTS_DIR, f"{tag}_benign.csv"), index=False)
    ex.to_csv(os.path.join(C.RESULTS_DIR, f"{tag}_examples.csv"), index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200)
    print(f"\n[stage5] {args.detector} alerts explained by rules {args.rules} "
          f"(reason given when a rule's evidence is rarer than {REASON_LEVEL:.0%} of normal traffic)")
    print(cov.groupby("heldout").mean(numeric_only=True).drop(columns=["seed"]).round(4).to_string())
    print("\n[stage5] benign false alarms: reason and service")
    print(ben.groupby(["reason", "dst_port", "proto"])["alerts"].sum().sort_values(ascending=False)
          .head(12).to_string() if len(ben) else "   none")
    print("\n[stage5] example explanations (2 per group):")
    for h, g in ex.groupby("heldout"):
        for _, r in g.head(2).iterrows():
            print(f"  [{h} | {r.true_label} | {r.src_ip} -> {r.dst_ip}:{r.dst_port}]\n     {r.explanation}")
    print(f"\nsaved -> {os.path.join(C.RESULTS_DIR, tag + '_coverage.csv')}")


if __name__ == "__main__":
    main()
