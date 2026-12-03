"""
incident_report.py - how many INDEPENDENT events stand behind each result?

Run:  python -m v2.incident_report <system> [<system> ...]
      e.g. python -m v2.incident_report fuse_all gbm_flow_category_bal ae_flow+window_category

Flow-level recall treats every flow as an independent sample, but the flows of one attack
run from one host are not independent. Here the unit is an INCIDENT = (source host, raw
attack label), e.g. (172.16.0.1, DoS Hulk) or (192.168.10.8, Infiltration - Portscan).

For every system and held-out unit this reports
  flow_recall        usual flow-level recall @ 1% FPR (mean over seeds)
  incident_recall    mean over incidents of each incident's recall (each incident weighs 1)
  ci95               bootstrap 95% CI resampling INCIDENTS (not flows); "single incident"
                     when only one exists - no confidence statement is possible then
  n_incidents, n_hosts, source_types
and, per system, flow-weighted recall over all held-out flows and the macro over units.
Outputs results/incidents_detail.csv, results/incidents_summary.csv.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from v2 import config as C

B = 2000
DEDICATED_BENIGN_SHARE = 0.05


def main():
    systems = sys.argv[1:]
    if not systems:
        sys.exit("usage: python -m v2.incident_report <system> [...]")
    flows = pd.read_parquet(C.FLOWS_PARQUET, columns=["src_ip", "label", "family"])
    src = flows["src_ip"].astype(str).to_numpy()
    lab = flows["label"].astype(str).to_numpy()
    ben_share = (flows["family"].astype(str) == "BENIGN").groupby(flows["src_ip"].astype(str)).mean()

    detail = []
    for name in systems:
        files = sorted(glob.glob(os.path.join(C.RESULTS_DIR, "scores", name, "*.npz")))
        if not files:
            print(f"[incident] no scores for {name} - skipped")
            continue
        for f in files:
            z = np.load(f)
            t1 = float(z["thresholds"][list(z["fprs"]).index(C.PRIMARY_FPR)])
            base = os.path.basename(f)
            unit = base.rsplit("_s", 1)[0].replace("_", " ")
            seed = int(base.rsplit("_s", 1)[1].split(".")[0])
            idx = z["idx_heldout"]
            d = pd.DataFrame({"host": src[idx], "label": lab[idx], "hit": z["s_heldout"] > t1})
            g = d.groupby(["host", "label"]).agg(flows=("hit", "size"), hits=("hit", "sum")).reset_index()
            g.insert(0, "seed", seed)
            g.insert(0, "heldout", unit)
            g.insert(0, "system", name)
            detail.append(g)
    if not detail:
        sys.exit("[incident] nothing to report")
    det = pd.concat(detail, ignore_index=True)
    det["recall"] = det["hits"] / det["flows"]
    det["source_type"] = np.where(det["host"].map(ben_share).fillna(0).to_numpy() < DEDICATED_BENIGN_SHARE,
                                  "dedicated", "mixed")
    det["incident"] = det["host"] + " | " + det["label"]
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    det.to_csv(os.path.join(C.RESULTS_DIR, "incidents_detail.csv"), index=False)

    rng = np.random.default_rng(0)
    rows = []
    for (name, unit), g in det.groupby(["system", "heldout"], sort=False):
        per_inc = g.groupby("incident").agg(recall=("recall", "mean"), flows=("flows", "mean"),
                                           stype=("source_type", "first"))
        flow_recall = (g.groupby("seed")["hits"].sum() / g.groupby("seed")["flows"].sum()).mean()
        vals = per_inc["recall"].to_numpy()
        if len(vals) > 1:
            boots = rng.choice(vals, size=(B, len(vals)), replace=True).mean(axis=1)
            ci = f"[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]"
        else:
            ci = "single incident"
        rows.append({"system": name, "heldout": unit, "flow_recall": round(float(flow_recall), 4),
                     "incident_recall": round(float(vals.mean()), 4), "ci95_over_incidents": ci,
                     "n_incidents": int(len(vals)), "n_hosts": int(g["host"].nunique()),
                     "source_types": "/".join(sorted(per_inc["stype"].unique())),
                     "min_incident_recall": round(float(vals.min()), 4),
                     "max_incident_recall": round(float(vals.max()), 4)})
    summ = pd.DataFrame(rows)

    # per-system aggregates: macro over units, and flow-weighted over all held-out flows
    agg = []
    for name, g in det.groupby("system", sort=False):
        fw = (g.groupby("seed")["hits"].sum() / g.groupby("seed")["flows"].sum()).mean()
        s = summ[summ["system"] == name]
        agg.append({"system": name, "macro_flow_recall": round(float(s["flow_recall"].mean()), 4),
                    "macro_incident_recall": round(float(s["incident_recall"].mean()), 4),
                    "flow_weighted_recall": round(float(fw), 4),
                    "total_incidents": int(s["n_incidents"].sum()), "total_hosts": int(g["host"].nunique())})
    agg = pd.DataFrame(agg)
    summ.to_csv(os.path.join(C.RESULTS_DIR, "incidents_summary.csv"), index=False)
    agg.to_csv(os.path.join(C.RESULTS_DIR, "incidents_aggregate.csv"), index=False)

    pd.set_option("display.width", 250)
    print("[incident] recall @ 1% FPR by INCIDENT (source host x attack label); CI resamples incidents")
    print(summ.to_string(index=False))
    print("\n[incident] per system: macro over units (flow- and incident-level) and flow-weighted recall")
    print(agg.to_string(index=False))
    print("\n[incident] independent events per held-out unit:")
    print(det.drop_duplicates(["heldout", "incident"]).groupby("heldout")
          .agg(incidents=("incident", "nunique"), hosts=("host", "nunique")).to_string())


if __name__ == "__main__":
    main()
