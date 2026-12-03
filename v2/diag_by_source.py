"""
diag_by_source.py - does detection depend on WHICH HOST sent the traffic?

Run:  python -m v2.diag_by_source <result name> [<result name> ...]
      e.g. python -m v2.diag_by_source gbm_flow+window_category gbm_flow_category_bal

In CIC-IDS2017 most attacks come from dedicated attacker hosts that send no benign
traffic, while Bot (and Infiltration-Portscan) come from ordinary workstations whose
traffic is mostly benign. If a model's recall is high on dedicated-attacker sources
and near zero on mixed hosts, it has learned "what the attacker's host looks like",
not the attack behaviour.

For every held-out flow this reports recall@1% FPR grouped by
  (raw label, source IP, source type), where source type is
    dedicated  - the source IP sends < 5% benign flows across the whole capture
    mixed      - the source IP is mostly a normal host
Outputs results/diag_source_<name>.csv and prints the table.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from v2 import config as C

DEDICATED_BENIGN_SHARE = 0.05


def source_profile(flows):
    ben = (flows["family"].astype(str) == "BENIGN")
    prof = ben.groupby(flows["src_ip"]).mean().rename("src_benign_share").to_frame()
    prof["src_total_flows"] = flows.groupby("src_ip").size()
    prof["source_type"] = np.where(prof["src_benign_share"] < DEDICATED_BENIGN_SHARE, "dedicated", "mixed")
    return prof


def diagnose(name, flows, prof):
    files = sorted(glob.glob(os.path.join(C.RESULTS_DIR, "scores", name, "*.npz")))
    if not files:
        print(f"[diag] no saved scores for {name} - rerun baseline_gbm to save scores")
        return None
    rows = []
    for f in files:
        z = np.load(f)
        fprs = list(z["fprs"])
        t1 = float(z["thresholds"][fprs.index(C.PRIMARY_FPR)])
        unit = os.path.basename(f).rsplit("_s", 1)[0].replace("_", " ")
        idx = z["idx_heldout"]
        sub = flows.iloc[idx][["label", "src_ip"]].copy()
        sub["hit"] = z["s_heldout"] > t1
        sub = sub.join(prof, on="src_ip")
        g = (sub.groupby(["label", "source_type", "src_ip"], observed=True)
             .agg(flows=("hit", "size"), recall_at_1pct=("hit", "mean"),
                  src_benign_share=("src_benign_share", "first"))
             .reset_index())
        g.insert(0, "heldout", unit)
        rows.append(g)
    out = pd.concat(rows, ignore_index=True).sort_values(["heldout", "flows"], ascending=[True, False])
    out["recall_at_1pct"] = out["recall_at_1pct"].round(4)
    out["src_benign_share"] = out["src_benign_share"].round(4)
    out.to_csv(os.path.join(C.RESULTS_DIR, f"diag_source_{name}.csv"), index=False)

    summary = (out.assign(hits=out["flows"] * out["recall_at_1pct"])
               .groupby(["heldout", "source_type"])[["flows", "hits"]].sum())
    summary["recall_at_1pct"] = (summary["hits"] / summary["flows"]).round(4)
    pd.set_option("display.width", 200)
    print(f"\n==================== {name} ====================")
    print("recall@1% by source type (dedicated attacker host vs mixed/normal host):")
    print(summary[["flows", "recall_at_1pct"]].to_string())
    print("\nlargest sources per held-out unit:")
    print(out.groupby("heldout").head(4).to_string(index=False))
    return out


def main():
    names = sys.argv[1:]
    if not names:
        sys.exit("usage: python -m v2.diag_by_source <result name> [...]")
    flows = pd.read_parquet(C.FLOWS_PARQUET, columns=["src_ip", "label", "family"])
    prof = source_profile(flows)
    for n in names:
        diagnose(n, flows, prof)


if __name__ == "__main__":
    main()
