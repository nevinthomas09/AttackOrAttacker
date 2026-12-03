"""
tier4_verdicts.py - apply the rules fixed in DECISIONS_TIER4.md, mechanically, and report the
paired incident-level intervals (F6) and the 0.1% operating point (F7).

Run:  python -m v2.tier4_verdicts
Reads scores/<system>/*.npz (written by each model) and results/<system>.csv.
Writes results/tier4/TIER4_VERDICTS.md, results/tier4/paired_intervals.csv,
       results/tier4/per_incident_recall.csv, results/tier4/operating_point_0.1.csv.
Every threshold below is copied from DECISIONS_TIER4.md; nothing here may change after results are seen.
"""
import glob
import os

import numpy as np
import pandas as pd

from v2 import config as C
from v2.tier2_verdicts import FPR_GUARD, MIN_GAIN, MIN_SEEDS, compare, incident_table

T4 = os.path.join(C.RESULTS_DIR, "tier4")
B = 10_000

REF = "mlp_ref_category_hd"
RULES = "rules_v1c_category"
GBM = "gbm_flow_category_bal_hd"
LTN = {1: "mlp_ltnrules_category_hd", 5: "mlp_ltnrules_category_hd_w5", 10: "mlp_ltnrules_category_hd_w10"}
AUG = {1: "mlp_augment_category_hd", 5: "mlp_augment_category_hd_w5", 10: "mlp_augment_category_hd_w10"}
NB = {"mlp_ltnrules_category_hd": "mlp_ltnrules_category_hd_nb", "mlp_augment_category_hd": "mlp_augment_category_hd_nb"}
GBM_FW, GBM_FW_RULES = "gbm_flow+window_category_hd", "gbm_flow+window_category_hd_rules"

# R0: re-runs must reproduce Tiers 1-3 (incident macro, 3 decimals; GBM-flow+window at flow level)
EXPECTED_INCIDENT = {REF: 0.004, LTN[1]: 0.353, LTN[5]: 0.443, LTN[10]: 0.440, AUG[1]: 0.445,
                     RULES: 0.258, GBM: 0.269}
EXPECTED_FLOW = {GBM_FW: 0.197}


def per_seed(name, src, lab):
    t = incident_table(name, src, lab)
    if t.empty:
        return None, None
    return t.groupby("seed")["inc_recall"].mean(), t["fpr"].mean()


def three_way(a, b, src, lab, labels):
    """d = a - b per seed. labels = (a better, b better, neither)."""
    sa, fa = per_seed(a, src, lab)
    sb, fb = per_seed(b, src, lab)
    if sa is None or sb is None:
        return "missing scores", ""
    seeds = sorted(set(sa.index) & set(sb.index))
    d = sa.loc[seeds] - sb.loc[seeds]
    if fa > FPR_GUARD or fb > FPR_GUARD:
        v = "invalid operating point"
    elif d.mean() >= MIN_GAIN and (d > 0).sum() >= MIN_SEEDS:
        v = labels[0]
    elif -d.mean() >= MIN_GAIN and (d < 0).sum() >= MIN_SEEDS:
        v = labels[1]
    else:
        v = labels[2]
    detail = (f"{a} {sa.mean():.3f} vs {b} {sb.mean():.3f}; mean paired difference {d.mean():+.3f}; "
              f"{a} higher in {(d > 0).sum()}/{len(seeds)} seeds; FPR {fa:.4f} / {fb:.4f}")
    return v, detail


def per_incident(name, src, lab):
    """Recall per incident (source host x raw label), mean over seeds."""
    parts = []
    for f in glob.glob(os.path.join(C.RESULTS_DIR, "scores", name, "*.npz")):
        z = np.load(f)
        t1 = float(z["thresholds"][list(z["fprs"]).index(C.PRIMARY_FPR)])
        idx = z["idx_heldout"]
        d = pd.DataFrame({"inc": pd.Series(src[idx]) + " | " + pd.Series(lab[idx]), "hit": z["s_heldout"] > t1})
        parts.append(d.groupby("inc")["hit"].mean())
    if not parts:
        return None
    return pd.concat(parts, axis=1).mean(axis=1).rename(name)


def paired_interval(P, a, b, rng):
    x = (P[a] - P[b]).dropna().to_numpy()
    boots = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"a": a, "b": b, "incidents": len(x), "mean_diff": round(float(x.mean()), 3),
            "ci95_lo": round(float(lo), 3), "ci95_hi": round(float(hi), 3),
            "distinguishable": bool(lo > 0 or hi < 0),
            "a_better": int((x > 0.01).sum()), "b_better": int((x < -0.01).sum()),
            "within_0.01": int((np.abs(x) <= 0.01).sum())}


def main():
    flows = pd.read_parquet(C.FLOWS_PARQUET, columns=["src_ip", "label"])
    src, lab = flows["src_ip"].astype(str).to_numpy(), flows["label"].astype(str).to_numpy()
    os.makedirs(T4, exist_ok=True)
    out = ["# Tier 4 verdicts (rules from DECISIONS_TIER4.md)\n"]

    # ---- R0 reproduction
    lines, ok = [], True
    for n, exp in EXPECTED_INCIDENT.items():
        s, _ = per_seed(n, src, lab)
        got = None if s is None else round(float(s.mean()), 3)
        same = got is not None and abs(got - exp) < 5e-4
        ok &= same
        lines.append(f"| {n} | incident | {exp:.3f} | {got if got is not None else 'missing'} | {'yes' if same else 'NO'} |")
    for n, exp in EXPECTED_FLOW.items():
        p = os.path.join(C.RESULTS_DIR, f"{n}.csv")
        got = round(float(pd.read_csv(p).groupby("seed")["recall@1%"].mean().mean()), 3) if os.path.exists(p) else None
        same = got is not None and abs(got - exp) < 5e-4
        ok &= same
        lines.append(f"| {n} | flow | {exp:.3f} | {got if got is not None else 'missing'} | {'yes' if same else 'NO'} |")
    out.append(f"## R0 reproduction: **{'REPRODUCED' if ok else 'NOT REPRODUCED - stop, verdicts below are not valid'}**\n"
               "| system | level | Tiers 1-3 | this run | equal |\n|---|---|---|---|---|\n" + "\n".join(lines) + "\n")

    # ---- H8: logic vs data at matched weight
    for w in (5, 10):
        v, d = three_way(LTN[w], AUG[w], src, lab,
                         ("logic better", "augmentation better", "no detectable difference"))
        out.append(f"## H8 (weight {w}): **{v}**\n{d}\n")

    # ---- H9: benign flows in S_R
    for full, nb in NB.items():
        v, d = three_way(nb, full, src, lab,
                         ("benign rule points harmful", "benign rule points needed", "robust (no detectable difference)"))
        out.append(f"## H9 ({full}): **{v}**\n{d}\n")

    # ---- H10: the same knowledge in a GBM (H1 criteria via tier2_verdicts.compare)
    v, d = compare(GBM_FW_RULES, GBM_FW, src, lab)
    out.append(f"## H10 (rule-derived data in GBM-flow+window): **{v}**\n{d}\n")

    # ---- F6: paired incident-level intervals (reporting rule, no decision)
    systems = [REF, RULES, GBM, GBM_FW, GBM_FW_RULES] + list(LTN.values()) + list(AUG.values()) + list(NB.values())
    cols = [s for s in (per_incident(n, src, lab) for n in systems) if s is not None]
    P = pd.concat(cols, axis=1)
    P.round(4).to_csv(os.path.join(T4, "per_incident_recall.csv"))
    rng = np.random.default_rng(0)
    pairs = []
    for k in list(LTN.values()) + list(AUG.values()) + list(NB.values()):
        for b in (RULES, REF, GBM):
            pairs.append((k, b))
    for w in (1, 5, 10):
        pairs.append((LTN[w], AUG[w]))
    pairs += [(GBM_FW_RULES, GBM_FW), (GBM_FW_RULES, RULES)]
    pi = pd.DataFrame([paired_interval(P, a, b, rng) for a, b in pairs if a in P and b in P])
    pi.to_csv(os.path.join(T4, "paired_intervals.csv"), index=False)
    out.append("## F6: paired differences in incident recall (bootstrap over incidents, B=10,000; report only)\n"
               "`distinguishable` = the 95% interval excludes 0. Per-incident recall is the mean over seeds, so the\n"
               "interval reflects incident sampling only, not training variation.\n\n" + pi.to_string(index=False) + "\n")

    # ---- F7: the 0.1% operating point (report only)
    rows = []
    for n in systems:
        p = os.path.join(C.RESULTS_DIR, f"{n}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        rows.append({"system": n, "macro_recall@1%": round(d.groupby("seed")["recall@1%"].mean().mean(), 3),
                     "macro_recall@0.1%": round(d.groupby("seed")["recall@0.1%"].mean().mean(), 3),
                     "achieved_fpr@0.1%_mean": round(d["fpr@0.1%"].mean(), 4),
                     "achieved_fpr@0.1%_max": round(d["fpr@0.1%"].max(), 4)})
    op = pd.DataFrame(rows)
    op.to_csv(os.path.join(T4, "operating_point_0.1.csv"), index=False)
    out.append("## F7: nominal 0.1% FPR operating point (report only)\n" + op.to_string(index=False) + "\n")

    txt = "\n".join(out)
    open(os.path.join(T4, "TIER4_VERDICTS.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
