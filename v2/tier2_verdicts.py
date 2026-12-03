"""
tier2_verdicts.py - apply the decision rules fixed in DECISIONS_TIER2.md, mechanically.

Run:  python -m v2.tier2_verdicts
Writes results/tier2/TIER2_VERDICTS.md. Every threshold below is copied from the decision document;
nothing here may be changed after results are seen.
"""
import glob
import os

import numpy as np
import pandas as pd

from v2 import config as C

T2 = os.path.join(C.RESULTS_DIR, "tier2")
MIN_GAIN, MIN_SEEDS, DROP, FPR_GUARD = 0.05, 4, 0.05, 0.015


def incident_table(name, src, lab):
    """per (seed, unit): incident-level recall = mean over (host, label) incidents."""
    rows = []
    for f in glob.glob(os.path.join(C.RESULTS_DIR, "scores", name, "*.npz")):
        z = np.load(f)
        t1 = float(z["thresholds"][list(z["fprs"]).index(C.PRIMARY_FPR)])
        base = os.path.basename(f)
        unit, seed = base.rsplit("_s", 1)[0].replace("_", " "), int(base.rsplit("_s", 1)[1].split(".")[0])
        d = pd.DataFrame({"h": src[z["idx_heldout"]], "l": lab[z["idx_heldout"]], "hit": z["s_heldout"] > t1})
        rows.append({"seed": seed, "unit": unit, "inc_recall": d.groupby(["h", "l"])["hit"].mean().mean(),
                     "fpr": float((z["s_test_benign"] > t1).mean())})
    return pd.DataFrame(rows)


def compare(new, ref, src, lab):
    a, b = incident_table(new, src, lab), incident_table(ref, src, lab)
    if a.empty or b.empty:
        return None, f"missing scores for {new if a.empty else ref}"
    ma, mb = a.groupby("seed")["inc_recall"].mean(), b.groupby("seed")["inc_recall"].mean()
    seeds = sorted(set(ma.index) & set(mb.index))
    diff = (ma.loc[seeds] - mb.loc[seeds])
    ua, ub = a.groupby("unit")["inc_recall"].mean(), b.groupby("unit")["inc_recall"].mean()
    drops = (ub - ua)[(ub - ua) > DROP].round(3).to_dict()
    fa, fb = a["fpr"].mean(), b["fpr"].mean()
    guard = fa <= FPR_GUARD and fb <= FPR_GUARD
    ok = diff.mean() >= MIN_GAIN and (diff > 0).sum() >= MIN_SEEDS and not drops
    verdict = "invalid operating point" if not guard else ("SUPPORTED" if ok else "NOT supported")
    detail = (f"primary metric (incident macro, host-disjoint): {new} {ma.mean():.3f} vs {ref} {mb.mean():.3f}; "
              f"mean paired gain {diff.mean():+.3f}; positive in {(diff > 0).sum()}/{len(seeds)} seeds; "
              f"category drops >{DROP}: {drops or 'none'}; FPR {fa:.4f} / {fb:.4f}")
    return verdict, detail


def main():
    flows = pd.read_parquet(C.FLOWS_PARQUET, columns=["src_ip", "label"])
    src, lab = flows["src_ip"].astype(str).to_numpy(), flows["label"].astype(str).to_numpy()
    out = ["# Tier 2 verdicts (rules from DECISIONS_TIER2.md)\n"]
    for h, new in (("H1 (rule-axiom LTN)", "mlp_ltnrules_category_hd"), ("H2 (label-axiom hybrid loss)", "mlp_ltnlabels_category_hd")):
        v, d = compare(new, "mlp_ref_category_hd", src, lab)
        out.append(f"## {h}: **{v}**\n{d}\n")
    p = os.path.join(T2, "hindy_reproduction_check.csv")
    if os.path.exists(p):
        chk = pd.read_csv(p)
        out.append("## H3 (Hindy reproduction)\n" + chk.round(2).to_string(index=False) + "\n")
    rows = []
    for n in ("ae_flow+window_category", "iforest_category", "ocsvm_category", "hindy_ae_category",
              "ae_flow+window_category_hd", "iforest_category_hd", "ocsvm_category_hd", "hindy_ae_category_hd"):
        t = incident_table(n, src, lab)
        if not t.empty:
            rows.append({"system": n, "incident_macro": round(t.groupby("seed")["inc_recall"].mean().mean(), 3),
                         "fpr": round(t["fpr"].mean(), 4)})
    if rows:
        out.append("## H4 / H3-B (label-free baselines, incident macro @ 1% FPR)\n" + pd.DataFrame(rows).to_string(index=False) + "\n")
    p = os.path.join(T2, "transfer2018_coral.csv")
    if os.path.exists(p):
        c = pd.read_csv(p)
        m = c.groupby(["system", "seed"])["recall@1%"].mean().unstack(0)
        diff = m["gbm_fw_coral"] - m["gbm_fw_ref"]
        fpr = c.groupby("system")["fpr@1%"].mean()
        guard = (fpr <= FPR_GUARD).all()
        ok = diff.mean() >= MIN_GAIN and (diff > 0).sum() >= MIN_SEEDS
        v = "invalid operating point" if not guard else ("SUPPORTED" if ok else "NOT supported")
        out.append(f"## H5 (CORAL): **{v}**\nscenario-B macro coral {m['gbm_fw_coral'].mean():.3f} vs ref "
                   f"{m['gbm_fw_ref'].mean():.3f}; gain {diff.mean():+.3f}; positive in {(diff > 0).sum()}/{len(diff)} seeds; "
                   f"FPR {fpr.round(4).to_dict()}\n")
    os.makedirs(T2, exist_ok=True)
    txt = "\n".join(out)
    open(os.path.join(T2, "TIER2_VERDICTS.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
