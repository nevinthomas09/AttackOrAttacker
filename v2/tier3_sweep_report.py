"""
tier3_sweep_report.py - axiom-weight sensitivity check for the LTN model (DECISIONS_TIER3.md, amendment 1).

Run:  python -m v2.tier3_sweep_report
Reports, for host-disjoint CIC-IDS2017, incident-level macro recall per seed and per category for the LTN model at
axiom weights 1 (fixed in advance), 5 and 10, next to the rule-derived augmentation model. No decision rule; H7 keeps its
verdict (weight 1). Output: results/tier3/axiom_weight_sweep.md
"""
import os

import pandas as pd

from v2 import config as C
from v2.tier2_verdicts import incident_table

SYSTEMS = [("mlp_ltnrules_category_hd", "LTN, weight 1 (fixed in advance)"),
           ("mlp_ltnrules_category_hd_w5", "LTN, weight 5"),
           ("mlp_ltnrules_category_hd_w10", "LTN, weight 10"),
           ("mlp_augment_category_hd", "rule-derived augmentation")]


def main():
    flows = pd.read_parquet(C.FLOWS_PARQUET, columns=["src_ip", "label"])
    src, lab = flows["src_ip"].astype(str).to_numpy(), flows["label"].astype(str).to_numpy()
    rows, cats = [], []
    aug = incident_table("mlp_augment_category_hd", src, lab)
    aug_seed = aug.groupby("seed")["inc_recall"].mean() if not aug.empty else None
    for n, desc in SYSTEMS:
        t = incident_table(n, src, lab)
        if t.empty:
            continue
        ps = t.groupby("seed")["inc_recall"].mean()
        r = {"system": desc, "incident_macro": round(ps.mean(), 3), "std": round(ps.std(), 3),
             "fpr": round(t["fpr"].mean(), 4)}
        if aug_seed is not None and n != "mlp_augment_category_hd":
            d = ps - aug_seed.reindex(ps.index)
            r["minus_augmentation"] = round(d.mean(), 3)
            r["seeds_above_augmentation"] = f"{int((d > 0).sum())}/{len(d)}"
        rows.append(r)
        cats.append(t.groupby("unit")["inc_recall"].mean().rename(desc))
    out = ["# Axiom-weight sensitivity (host-disjoint, incident-level, 1% FPR)\n",
           pd.DataFrame(rows).to_string(index=False), "\nPer category:\n", pd.concat(cats, axis=1).round(3).to_string()]
    os.makedirs(os.path.join(C.RESULTS_DIR, "tier3"), exist_ok=True)
    txt = "\n".join(out)
    open(os.path.join(C.RESULTS_DIR, "tier3", "axiom_weight_sweep.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
