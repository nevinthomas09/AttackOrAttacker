"""
final_report.py - builds the final tables from all result files.

Run:  python -m v2.final_report
Writes results/FINAL_REPORT.md and prints it.

Tables
  1. Detection, category-level leave-one-out, recall @ 1% FPR, mean ± std over seeds
     (+ macro, + achieved FPR). Only seeds present for ALL systems are used, so every
     system is compared on the same seeds.
  1b. DIAGNOSTIC: recall with the threshold forced to exactly 1% FPR on TEST benign.
     Not deployable (it looks at test data); it only separates ranking quality from
     calibration shift when validation and test benign differ (e.g. a large port-less
     5-tuple group landing in test for some seeds).
  2. Recall by source type (dedicated attacker host vs mixed / normal host), pooled
     over seeds - the confound check.
  3. Explanation layer: coverage and correctness.
  4. CSE-CIC-IDS2018 transfer (if run).
  4b. Fairness control: autoencoders given the same 2018-benign access as the rules (if run).
Missing inputs are skipped with a note, never guessed.
"""
import os

import numpy as np
import pandas as pd

from v2 import config as C

SYSTEMS = [
    ("fuse_all", "Fused detector (GBM flow bal + GBM flow+window + AE flow+window)"),
    ("gbm_flow_category_bal", "GBM flow, balanced (supervised)"),
    ("gbm_flow+window_category", "GBM flow + window (supervised)"),
    ("ae_flow+window_category", "Autoencoder flow + window (label-free)"),
    ("ae_flow_category", "Autoencoder flow only (label-free)"),
    ("rules_v1c_category", "Rules v1c alone (label-free, untrained)"),
    ("rules_v2_category", "Rules v2 alone (Beacon2, post-hoc)"),
    ("fuse4_v2", "Fused + rules v2"),
    ("labelfree_v2", "Label-free: AE + rules v2"),
]
SHORTCUT = [
    ("gbm_flow_category_bal_keepfp", "GBM flow, balanced, WITH 3 fingerprint features"),
    ("gbm_flow_category_bal", "GBM flow, balanced, without (as in table 1)"),
    ("gbm_window_category_only3", "GBM on 3 host statistics only"),
    ("gbm_flow+window_category", "GBM flow + window (101 features, as in table 1)"),
]
HOST_DISJOINT = [
    ("gbm_flow_category_bal_hd", "GBM flow, balanced"),
    ("gbm_flow+window_category_hd", "GBM flow + window"),
    ("ae_flow+window_category_hd", "Autoencoder flow + window"),
    ("fuse_all_hd", "Fused detector"),
]
HOST_SPLIT = [
    ("gbm_flow_category_bal_hb", "GBM flow, balanced"),
    ("gbm_flow+window_category_hb", "GBM flow + window"),
    ("ae_flow+window_category_hb", "Autoencoder flow + window"),
    ("fuse_all_hb", "Fused detector"),
]
METRIC = f"recall@{C.PRIMARY_FPR * 100:g}%"
FPR = f"fpr@{C.PRIMARY_FPR * 100:g}%"


def md(df, index=False):
    """Markdown table; plain text if the optional 'tabulate' package is missing."""
    try:
        return df.to_markdown(index=index)
    except ImportError:
        return "```\n" + df.to_string(index=index) + "\n```"


def fmt(m, s):
    return f"{m:.3f}" if np.isnan(s) else f"{m:.3f} ± {s:.3f}"


def detection_table(group, units=None):
    """mean ± std over the seeds common to every system in the group."""
    present = {n: load(n) for n, _ in group}
    present = {n: d for n, d in present.items() if d is not None}
    if not present:
        return None, []
    common = sorted(set.intersection(*[set(d["seed"]) for d in present.values()]))
    units = units or sorted(set.union(*[set(d["heldout"]) for d in present.values()]))
    rows = []
    for n, desc in group:
        d = present.get(n)
        if d is None:
            continue
        d = d[d["seed"].isin(common)]
        r = {"system": desc}
        for u in units:
            v = d.loc[d["heldout"] == u, METRIC]
            r[u] = fmt(v.mean(), v.std()) if len(v) else "-"
        macro = d.groupby("seed")[METRIC].mean()
        r["macro"] = fmt(macro.mean(), macro.std())
        r["achieved FPR"] = f"{d[FPR].mean():.4f}"
        rows.append(r)
    return pd.DataFrame(rows), common


def load(name):
    p = os.path.join(C.RESULTS_DIR, f"{name}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def main():
    out = ["# Final report - neuro-symbolic zero-day IDS (v2)\n"]
    frames = {n: load(n) for n, _ in SYSTEMS}
    present = {n: d for n, d in frames.items() if d is not None}
    missing = [n for n in frames if frames[n] is None]
    if not present:
        raise SystemExit("no result files found")
    common = sorted(set.intersection(*[set(d["seed"]) for d in present.values()]))
    out.append(f"Seeds used (common to all systems): {common}  \n"
               f"Protocol: category-level leave-one-out, grouped 5-tuple split, corrected labels, "
               f"threshold from validation benign at {C.PRIMARY_FPR:.0%} FPR.\n")
    if missing:
        out.append(f"Not run (skipped): {missing}\n")

    # ---- table 1
    units = sorted(set.union(*[set(d["heldout"]) for d in present.values()]))
    rows = []
    for n, desc in SYSTEMS:
        d = present.get(n)
        if d is None:
            continue
        d = d[d["seed"].isin(common)]
        r = {"system": desc}
        for u in units:
            v = d.loc[d["heldout"] == u, METRIC]
            r[u] = fmt(v.mean(), v.std()) if len(v) else "-"
        macro = d.groupby("seed")[METRIC].mean()
        r["macro"] = fmt(macro.mean(), macro.std())
        r["achieved FPR"] = f"{d[FPR].mean():.4f}"
        rows.append(r)
    t1 = pd.DataFrame(rows)
    out.append(f"## 1. Detection - {METRIC} (mean ± std over seeds)\n")
    out.append(md(t1) + "\n")

    # ---- table 1b: FPR-matched diagnostic from saved per-flow scores
    import glob
    rows = []
    for n, desc in SYSTEMS:
        files = [f for f in glob.glob(os.path.join(C.RESULTS_DIR, "scores", n, "*.npz"))
                 if int(os.path.basename(f).rsplit("_s", 1)[1].split(".")[0]) in common]
        if not files:
            continue
        rec = {}
        for f in files:
            z = np.load(f)
            unit = os.path.basename(f).rsplit("_s", 1)[0].replace("_", " ")
            thr = np.quantile(z["s_test_benign"].astype(np.float64), 1 - C.PRIMARY_FPR, method="higher")
            rec.setdefault(unit, []).append(float((z["s_heldout"] > thr).mean()))
        r = {"system": desc}
        for u in units:
            v = np.array(rec.get(u, []))
            r[u] = fmt(v.mean(), v.std(ddof=1) if len(v) > 1 else np.nan) if len(v) else "-"
        r["macro"] = f"{np.mean([np.mean(v) for v in rec.values()]):.3f}"
        rows.append(r)
    if rows:
        out.append("## 1b. Diagnostic - recall at exactly 1% FPR on test benign (NOT deployable)\n")
        out.append("Threshold chosen on the test benign scores themselves. Use only to compare ranking quality "
                   "across seeds when the achieved FPR in table 1 drifts from 1%.\n")
        out.append(md(pd.DataFrame(rows)) + "\n")

    # ---- per-seed achieved FPR (makes calibration shift visible)
    fr = []
    for n, desc in SYSTEMS:
        d = present.get(n)
        if d is None:
            continue
        s = d[d["seed"].isin(common)].groupby("seed")[FPR].mean()
        fr.append({"system": desc, **{f"seed {k}": f"{v:.4f}" for k, v in s.items()}})
    out.append("### Achieved test-benign FPR per seed (target 0.0100)\n")
    out.append(md(pd.DataFrame(fr)) + "\n")

    # ---- table 1c-1e: shortcut controls, host-disjoint, host-split sensitivity
    for title, group, note in (
        ("1c. Shortcut controls (same balanced GBM as table 1)", SHORTCUT,
         "Top pair: fingerprint features in vs out. Bottom pair: 3 host statistics vs the full 101 features."),
        ("1d. Host-disjoint leave-one-out", HOST_DISJOINT,
         "Every flow from the held-out unit's source hosts is removed from training; a detector cannot "
         "succeed by recognising the attacker's machine. Compare with table 1."),
        ("1e. Host-split sensitivity", HOST_SPLIT,
         "Validation and test BENIGN come from different source hosts; checks whether the 1% FPR "
         "threshold holds on machines it was never calibrated on. Compare achieved FPR with table 1."),
    ):
        t, seeds_g = detection_table(group, units)
        if t is not None:
            out.append(f"## {title} - {METRIC}, seeds {seeds_g}\n")
            out.append(note + "\n")
            out.append(md(t) + "\n")

    # ---- table 1f: incident-level view
    p = os.path.join(C.RESULTS_DIR, "incidents_summary.csv")
    if os.path.exists(p):
        inc = pd.read_csv(p)
        agg = pd.read_csv(os.path.join(C.RESULTS_DIR, "incidents_aggregate.csv"))
        out.append("## 1f. Incident-level results (incident = source host x attack label)\n")
        out.append("flow_recall treats flows as independent; incident_recall weighs each incident once; the CI "
                   "resamples incidents. 'single incident' = no confidence statement possible.\n")
        out.append(md(inc) + "\n")
        out.append(md(agg) + "\n")

    # ---- table 2
    rows = []
    for n, desc in SYSTEMS:
        p = os.path.join(C.RESULTS_DIR, f"diag_source_{n}.csv")
        if not os.path.exists(p):
            continue
        g = pd.read_csv(p)
        g["hits"] = g["flows"] * g["recall_at_1pct"]
        s = g.groupby(["heldout", "source_type"])[["flows", "hits"]].sum()
        s["recall"] = s["hits"] / s["flows"]
        r = {"system": desc}
        for (u, st), v in s["recall"].items():
            r[f"{u} ({st})"] = f"{v:.3f}"
        rows.append(r)
    if rows:
        out.append("## 2. Recall @ 1% FPR by source type (pooled over seeds)\n")
        out.append("`dedicated` = host that sends <5% benign traffic (the attacker box); "
                   "`mixed` = ordinary / compromised host. Mixed-host rows are the realistic zero-day case.\n")
        out.append(md(pd.DataFrame(rows).fillna("-")) + "\n")

    # ---- table 3
    p = os.path.join(C.RESULTS_DIR, "explain_fuse_all_v1c_coverage.csv")
    if os.path.exists(p):
        e = pd.read_csv(p)
        cols = [c for c in ["alerts", "coverage", "correct_of_explained"] if c in e]
        t3 = e.groupby("heldout")[cols].mean().round(3)
        out.append("## 3. Explanation layer (rules v1c on fused alerts)\n")
        out.append("coverage = share of alerts with a rule-level reason; correct = share of those whose rule "
                   "matches the expected behaviour (fixed before running). BENIGN row = false alarms.\n")
        out.append(md(t3, index=True) + "\n")

    # ---- table 4
    p = os.path.join(C.RESULTS_DIR, "transfer2018.csv")
    if os.path.exists(p):
        t = pd.read_csv(p)
        agg = (t.groupby(["scenario", "system", "category"])
               .agg(recall=("recall@1%", "mean"), fpr=("fpr@1%", "mean"),
                    frozen_recall=("frozen_recall@1%", "mean"), frozen_fpr=("frozen_fpr@1%", "mean"),
                    n=("n", "first")).round(3).reset_index())
        out.append("## 4. CSE-CIC-IDS2018 transfer (trained on 2017, frozen)\n")
        out.append("recall/fpr: thresholds calibrated on 2018 benign only. frozen_*: 2017 thresholds "
                   "carried over unchanged (calibration drift).\n")
        out.append(md(agg) + "\n")

    # ---- table 4a: 2018 incident-level
    p = os.path.join(C.RESULTS_DIR, "transfer2018_incidents.csv")
    if os.path.exists(p):
        ti = pd.read_csv(p)
        ib = ti[ti["scenario"] == "B"].groupby(["system", "category", "host", "label"])["recall"].mean().reset_index()
        n_inc = ib.drop_duplicates(["category", "host", "label"]).groupby("category").size()
        ib = ib.groupby(["system", "category"])["recall"].mean().unstack()
        ib["incident_macro"] = ib.mean(axis=1)
        out.append("## 4a. CSE-CIC-IDS2018 scenario B, incident-level recall @ 1% FPR\n")
        out.append("Incidents per category: " + ", ".join(f"{k} {v}" for k, v in n_inc.items()) + "\n")
        out.append(md(ib.round(3), index=True) + "\n")

    # ---- table 4b
    p = os.path.join(C.RESULTS_DIR, "transfer2018_control.csv")
    if os.path.exists(p):
        c = pd.read_csv(p)
        piv = c.pivot_table(index="system", columns="category", values="recall@1%", aggfunc="mean")
        piv["macro"] = piv.mean(axis=1)
        piv["fpr@1%"] = c.groupby("system")["fpr@1%"].mean()
        t = pd.read_csv(os.path.join(C.RESULTS_DIR, "transfer2018.csv"))
        b = t[t["scenario"] == "B"]
        for sysname in ("rules_v1c", "rules_v2"):
            d = b[b["system"] == sysname]
            if len(d):
                row = d.groupby("category")["recall@1%"].mean()
                row["macro"] = d.groupby("seed")["recall@1%"].mean().mean()
                row["fpr@1%"] = d["fpr@1%"].mean()
                piv.loc[f"{sysname} (grounded on 2018, from table 4)"] = row
        out.append("## 4b. Fairness control - label-free systems on 2018, recall @ 1% FPR\n")
        out.append("Autoencoders given the same access as the rules (2018 benign only, no labels). Fixed in advance: "
                   "'rules transfer better' only if rules_v1c beats both adapted autoencoders.\n")
        out.append(md(piv.round(3), index=True) + "\n")

    report = "\n".join(out)
    path = os.path.join(C.RESULTS_DIR, "FINAL_REPORT.md")
    with open(path, "w") as fh:
        fh.write(report)
    print(report)
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
