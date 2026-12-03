"""
tier5_verdicts.py - apply DECISIONS_TIER5.md mechanically to the 2018 neuro-symbolic run.

Run:  python -m v2.tier5_verdicts        -> results/tier5/TIER5_VERDICTS.md
Constants are those of DECISIONS_TIER2.md (imported); nothing here may change after results are seen.
Incident-level macro recall (2018): per seed, mean over categories of the mean recall over that category's
incidents (source host x attack label); exactly as the Tier 1 2018 incident tables.
"""
import os

import numpy as np
import pandas as pd

from v2 import config as C
from v2.tier2_verdicts import FPR_GUARD, MIN_GAIN, MIN_SEEDS

OUT = os.path.join(C.RESULTS_DIR, "tier5")
DROP = 0.05
FPR_FLOOR = 0.005      # Amendment 1 (2026-10-15, after the first run): achieved FPR below half the 1 % target
R0_FLOW, R0_INC = 0.480, 0.415          # rules v1c grounded on 2018, scenario B (Tier 1)
B = 10_000
PRIMARY = [("ltn_w1", "ref"), ("aug_w1", "ref"), ("ltn_w1_local", "rules_2018"), ("aug_w1_local", "rules_2018")]


def per_seed_incident(inc, system):
    d = inc[inc.system == system]
    return d.groupby(["seed", "category"])["recall"].mean().groupby("seed").mean()


def per_cat_incident(inc, system):
    d = inc[inc.system == system]
    return d.groupby(["category", "host", "label"])["recall"].mean().groupby("category").mean()


def compare(res, inc, a, b):
    if a not in set(res.system) or b not in set(res.system):
        return "missing", f"missing {a if a not in set(res.system) else b}"
    ma, mb = per_seed_incident(inc, a), per_seed_incident(inc, b)
    seeds = sorted(set(ma.index) & set(mb.index))
    d = ma.loc[seeds] - mb.loc[seeds]
    ca, cb = per_cat_incident(inc, a), per_cat_incident(inc, b)
    drops = (cb - ca)[(cb - ca) > DROP].round(3).to_dict()
    fa, fb = res[res.system == a]["fpr@1%"].mean(), res[res.system == b]["fpr@1%"].mean()
    if fa > FPR_GUARD or fb > FPR_GUARD:
        v = "invalid operating point"
    elif fa < FPR_FLOOR or fb < FPR_FLOOR:      # Amendment 1: a degenerate threshold (ties at the top score)
        v = "invalid operating point (degenerate threshold)"
    elif d.mean() >= MIN_GAIN and (d > 0).sum() >= MIN_SEEDS and not drops:
        v = "SUPPORTED"
    else:
        v = "NOT supported"
    det = (f"incident macro {a} {ma.mean():.3f} vs {b} {mb.mean():.3f}; mean paired gain {d.mean():+.3f}; "
           f"positive in {(d > 0).sum()}/{len(seeds)} seeds; category drops >{DROP}: {drops or 'none'}; "
           f"FPR {fa:.4f} / {fb:.4f}")
    return v, det


def paired(inc, a, b, rng):
    """Paired difference in incident recall, stratified by category so that it estimates the same quantity as the
    primary metric (macro over categories of the mean over each category's incidents). Pooling incidents instead
    would let DoS (33 of 2018's 49 incidents) dominate. A category with one incident contributes its difference
    without resampling variance."""
    pa = inc[inc.system == a].groupby(["category", "host", "label"])["recall"].mean()
    pb = inc[inc.system == b].groupby(["category", "host", "label"])["recall"].mean()
    j = pa.index.intersection(pb.index)
    diff = pa.loc[j] - pb.loc[j]
    groups = [g.to_numpy() for _, g in diff.groupby(level="category")]
    boots = np.mean([rng.choice(g, size=(B, len(g)), replace=True).mean(axis=1) for g in groups], axis=0)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"a": a, "b": b, "incidents": int(len(diff)), "categories": len(groups),
            "macro_diff": round(float(np.mean([g.mean() for g in groups])), 3),
            "ci95_lo": round(float(lo), 3), "ci95_hi": round(float(hi), 3),
            "distinguishable": bool(lo > 0 or hi < 0)}


def main():
    res = pd.read_csv(os.path.join(OUT, "nesy2018.csv"))
    inc = pd.read_csv(os.path.join(OUT, "nesy2018_incidents.csv"))
    out = ["# Tier 5 verdicts (rules from DECISIONS_TIER5.md)\n"]

    r = res[res.system == "rules_2018"]
    flow = r.groupby("seed")["recall@1%"].mean().mean() if len(r) else np.nan
    incm = per_seed_incident(inc, "rules_2018").mean() if len(r) else np.nan
    ok = len(r) and round(flow, 3) == R0_FLOW and round(incm, 3) == R0_INC
    out.append(f"## R0 reproduction (rules v1c grounded on 2018, scenario B): **{'REPRODUCED' if ok else 'NOT REPRODUCED'}**\n"
               f"flow macro {flow:.3f} (Tier 1: {R0_FLOW}); incident macro {incm:.3f} (Tier 1: {R0_INC})\n")
    if not ok:
        out.append("Verdicts below are NOT valid until the difference is explained.\n")

    for h, a, b in (("H11 (LTN rule axioms, 2017-grounded)", "ltn_w1", "ref"),
                    ("H12 (rule-derived data, 2017-grounded)", "aug_w1", "ref"),
                    ("H13a (LTN, knowledge re-grounded on 2018 benign)", "ltn_w1_local", "ltn_w1"),
                    ("H13b (rule-derived data, re-grounded on 2018 benign)", "aug_w1_local", "aug_w1")):
        v, det = compare(res, inc, a, b)
        out.append(f"## {h}: **{v}**\n{det}\n")

    tab = res.pivot_table(index="system", columns="category", values="recall@1%", aggfunc="mean")
    tab["flow_macro"] = res.groupby(["system", "seed"])["recall@1%"].mean().groupby("system").mean()
    tab["incident_macro"] = pd.Series({s: per_seed_incident(inc, s).mean() for s in tab.index})
    tab["fpr@1%"] = res.groupby("system")["fpr@1%"].mean()
    if "recall@0.1%" in res:
        tab["macro@0.1%"] = res.groupby(["system", "seed"])["recall@0.1%"].mean().groupby("system").mean()
        tab["fpr@0.1%"] = res.groupby("system")["fpr@0.1%"].mean()
    out.append("## All systems, 2018 scenario B (mean of seeds)\n" + tab.round(3).to_string() + "\n")
    out.append("## Reported without decision: ltn_w5 vs ref\n" + compare(res, inc, "ltn_w5", "ref")[1] + "\n")

    rng = np.random.default_rng(0)
    rows = []
    for a, b in PRIMARY + [("ltn_w1", "rules_2018"), ("aug_w1", "rules_2018"), ("ltn_w5", "ref"),
                           ("ltn_w1", "aug_w1"), ("ltn_w1_local", "aug_w1_local")]:
        if a in set(inc.system) and b in set(inc.system):
            p = paired(inc, a, b, rng)
            p["primary"] = (a, b) in PRIMARY
            rows.append(p)
    if rows:
        out.append("## Paired incident-level differences (bootstrap over 2018 incidents within each category, "
                   "B=10,000; report only)\n"
                   "macro_diff is on the scale of the primary metric. Primary rows are the only ones interpreted. "
                   "Incidents are treated as exchangeable within a category although several share a source host, "
                   "so intervals are optimistic.\n" + pd.DataFrame(rows).to_string(index=False) + "\n")
    os.makedirs(OUT, exist_ok=True)
    txt = "\n".join(out)
    open(os.path.join(OUT, "TIER5_VERDICTS.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
