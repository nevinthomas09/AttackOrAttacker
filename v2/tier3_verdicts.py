"""
tier3_verdicts.py - apply the rules fixed in DECISIONS_TIER3.md, mechanically.

Run:  python -m v2.tier3_verdicts      -> results/tier3/TIER3_VERDICTS.md
Thresholds are copied from the decision document and must not change after results are seen.
"""
import os

import numpy as np
import pandas as pd

from v2 import config as C
from v2.tier2_verdicts import compare, incident_table

T3 = os.path.join(C.RESULTS_DIR, "tier3")


def per_seed(name, src, lab):
    t = incident_table(name, src, lab)
    return t, (t.groupby("seed")["inc_recall"].mean() if not t.empty else pd.Series(dtype=float))


def h6(model, ref_hd, matched, src, lab):
    t_m, m = per_seed(matched, src, lab)
    t_h, h = per_seed(ref_hd, src, lab)
    if m.empty or h.empty:
        return f"## H6 ({model}): missing scores ({matched if m.empty else ref_hd})\n"
    seeds = sorted(set(m.index) & set(h.index))
    d = m.loc[seeds] - h.loc[seeds]
    if d.mean() >= 0.10 and (d > 0).sum() >= 4:
        v = "Shortcut interpretation supported"
    elif d.mean() <= 0.05:
        v = "Data-quantity interpretation supported"
    else:
        v = "inconclusive"
    per_cat = pd.DataFrame({"size-matched": t_m.groupby("unit")["inc_recall"].mean(),
                            "host-disjoint": t_h.groupby("unit")["inc_recall"].mean()}).round(3)
    return (f"## H6 ({model}): **{v}**\nincident macro: size-matched {m.mean():.3f} vs host-disjoint {h.mean():.3f}; "
            f"difference {d.mean():+.3f}; size-matched higher in {(d > 0).sum()}/{len(seeds)} seeds; "
            f"FPR {t_m['fpr'].mean():.4f} / {t_h['fpr'].mean():.4f}\n\n{per_cat.to_string()}\n")


def h7(src, lab):
    t_l, l = per_seed("mlp_ltnrules_category_hd", src, lab)
    t_a, a = per_seed("mlp_augment_category_hd", src, lab)
    if l.empty or a.empty:
        return "## H7: missing scores\n"
    seeds = sorted(set(l.index) & set(a.index))
    d = l.loc[seeds] - a.loc[seeds]
    cl, ca = t_l.groupby("unit")["inc_recall"].mean(), t_a.groupby("unit")["inc_recall"].mean()
    drops = (ca - cl)[(ca - cl) > 0.05].round(3).to_dict()
    if d.mean() >= 0.05 and (d > 0).sum() >= 4 and not drops:
        v = "Logic adds value beyond augmentation"
    elif abs(d.mean()) < 0.05:
        v = "Logic and augmentation equivalent"
    elif -d.mean() >= 0.05 and (d < 0).sum() >= 4:
        v = "Augmentation better"
    else:
        v = "inconclusive"
    guard = max(t_l["fpr"].mean(), t_a["fpr"].mean()) <= 0.015
    if not guard:
        v = "invalid operating point"
    t_r, r = per_seed("rules_v1c_category", src, lab)
    tab = pd.DataFrame({"LTN (rule axioms)": cl, "augmentation (no logic)": ca,
                        "rules alone": t_r.groupby("unit")["inc_recall"].mean() if not t_r.empty else np.nan}).round(3)
    v_aug, d_aug = compare("mlp_augment_category_hd", "mlp_ref_category_hd", src, lab)
    return (f"## H7: **{v}**\nincident macro (host-disjoint): LTN {l.mean():.3f} vs augmentation {a.mean():.3f}; "
            f"difference {d.mean():+.3f}; LTN higher in {(d > 0).sum()}/{len(seeds)} seeds; LTN category drops >0.05 vs "
            f"augmentation: {drops or 'none'}; FPR {t_l['fpr'].mean():.4f} / {t_a['fpr'].mean():.4f}\n\n"
            f"{tab.to_string()}\nrules alone (incident macro): {r.mean() if not r.empty else float('nan'):.3f}\n\n"
            f"Augmentation vs reference MLP (H1 criteria, reported only): {v_aug} - {d_aug}\n")


def pooled_ci(names, src, lab, B=2000):
    import glob as _g
    rows = []
    rng = np.random.default_rng(0)
    for n in names:
        recs = []
        for f in _g.glob(os.path.join(C.RESULTS_DIR, "scores", n, "*.npz")):
            z = np.load(f)
            t1 = float(z["thresholds"][list(z["fprs"]).index(C.PRIMARY_FPR)])
            d = pd.DataFrame({"h": src[z["idx_heldout"]], "l": lab[z["idx_heldout"]], "hit": z["s_heldout"] > t1})
            recs.append(d.groupby(["h", "l"])["hit"].mean())
        if not recs:
            continue
        inc = pd.concat(recs, axis=1).mean(axis=1).to_numpy()
        boots = rng.choice(inc, size=(B, len(inc)), replace=True).mean(axis=1)
        rows.append({"system": n, "incidents": len(inc), "pooled_incident_recall": round(float(inc.mean()), 3),
                     "ci95": f"[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]"})
    return pd.DataFrame(rows)


def main():
    flows = pd.read_parquet(C.FLOWS_PARQUET, columns=["src_ip", "label"])
    src, lab = flows["src_ip"].astype(str).to_numpy(), flows["label"].astype(str).to_numpy()
    out = ["# Tier 3 verdicts (rules from DECISIONS_TIER3.md)\n"]
    out.append(h6("GBM-flow", "gbm_flow_category_bal_hd", "gbm_flow_category_bal_matched", src, lab))
    out.append(h6("reference MLP", "mlp_ref_category_hd", "mlp_ref_category_matched", src, lab))
    p = os.path.join(T3, "train_attack_counts_gbm.csv")
    if os.path.exists(p):
        c = pd.read_csv(p)
        out.append("### Training attack flows per fold (mean over seeds)\n" +
                   c.groupby(["heldout", "setting"])["train_attack_flows"].mean().unstack().round(0).to_string() + "\n")
    out.append(h7(src, lab))
    rows = []
    for n in ("gbm_flow_category_bal_hbb", "gbm_flow+window_category_hbb", "ae_flow+window_category_hbb", "fuse_all_hbb"):
        p = os.path.join(C.RESULTS_DIR, f"{n}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            rows.append({"system": n, **{f"seed {k}": round(v, 4) for k, v in d.groupby("seed")["fpr@1%"].mean().items()},
                         "macro recall": round(d.groupby("seed")["recall@1%"].mean().mean(), 3)})
    if rows:
        out.append("## F2: size-balanced host split - achieved test-benign FPR per seed\n" + pd.DataFrame(rows).to_string(index=False) + "\n")
    p = os.path.join(T3, "coral_sanity.csv")
    if os.path.exists(p):
        s = pd.read_csv(p)
        ok = bool(s.loc[s["check"].str.startswith("(a)"), "passes"].iloc[0])
        out.append(f"## F3: CORAL sanity - identity check {'PASSES (H5 stands)' if ok else 'FAILS (H5 withdrawn, rerun)'}\n"
                   + s.to_string(index=False) + "\n")
    p = os.path.join(C.RESULTS_DIR, "gbm_flow_category_bal_botbenign.csv")
    if os.path.exists(p):
        b = pd.read_csv(p)["recall@1%"]
        std = pd.read_csv(os.path.join(C.RESULTS_DIR, "gbm_flow_category_bal.csv"))
        hd = pd.read_csv(os.path.join(C.RESULTS_DIR, "gbm_flow_category_bal_hd.csv"))
        g = lambda d: d[d.heldout == "Bot"]["recall@1%"].mean()
        out.append(f"## F5: GBM-flow Bot recall - standard {g(std):.3f} | only Bot hosts' benign removed {b.mean():.3f} | "
                   f"host-disjoint {g(hd):.3f}\n")
    pc = pooled_ci(["mlp_ref_category_hd", "mlp_ltnrules_category_hd", "mlp_augment_category_hd", "rules_v1c_category",
                    "gbm_flow_category_bal_hd", "gbm_flow_category_bal_matched", "ae_flow+window_category_hd"], src, lab)
    if not pc.empty:
        out.append("## F4: pooled incident-level recall with bootstrap intervals over incidents\n" + pc.to_string(index=False) + "\n")
    os.makedirs(T3, exist_ok=True)
    txt = "\n".join(out)
    open(os.path.join(T3, "TIER3_VERDICTS.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
