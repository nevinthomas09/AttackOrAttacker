"""
tier5_nesy2018.py - do the knowledge-guided neural detectors transfer to CSE-CIC-IDS2018?

Run:  python -m v2.tier5_nesy2018 --seeds 42 7 13 101 2024
      python -m v2.tier5_nesy2018 --seeds 42 --categories DoS --systems ref --tag smoke   # quick check

Needs: 2017 Stage 1/2/2b outputs, stage4 rules v1c truths (rules_v1c_final_s<seed>.parquet), and the 2018
transfer preparation (python -m v2.transfer2018 prepare). Decision rules: DECISIONS_TIER5.md.

Scenario B, as in transfer2018.py: train on 2017 WITHOUT category C (5-tuple split, all hosts), test on 2018's C;
thresholds from the 2018 benign CALIBRATION half (99th percentile); metrics on the untouched benign TEST half
plus all 2018 flows of C. Nothing is tuned on 2018.

Every system uses the Tier 2-4 code unchanged (v2.tier2_mlp.train_mode / predict /
synthetic_rule_points; same MLP, loss, benign cap, seeds). Per (seed, C) the data, scaler and rule-region points
are built ONCE and shared by all systems, so systems differ only in their loss.
  ref           MLP, cross-entropy only
  ltn_w1        LTN rule axioms, axiom weight 1 (configuration fixed in advance)
  ltn_w5        LTN rule axioms, axiom weight 5 (reported, no decision)
  aug_w1        rule-derived data (augmentation), weight 1
  ltn_w1_local  LTN weight 1, rule-region SYNTHETIC points re-grounded on 2018 benign calibration traffic
  aug_w1_local  augmentation weight 1, same re-grounded points
2017-grounded S_R = 2017 training flows with calibrated rule truth >= 0.99 (any label) + 5,000 synthetic points
per rule built from 2017 training benign (exactly as Tiers 2-4). Locally grounded S_R = the SAME 2017 real
rule-region flows + 5,000 synthetic points per rule built from a seeded sample of 2018 benign calibration flows,
with 2018 calibration percentiles defining each rule's extreme region (label-free). Only the grounding of the
synthetic points differs between the two, so H13 tests re-grounding and nothing else (Tier 4 H9 showed that the
real points alone move the LTN by -0.066).
Calibration split (fixed before any run): the 2018 benign calibration half is split once, seeded (2018), into a
GROUNDING part (source of the local synthetic points) and a THRESHOLD part (thresholds of every neural system), so
no flow whose near-copy was trained on as Attack also sets a threshold. The rules comparator keeps the full
calibration half, exactly as transfer2018.py, so R0 is unchanged.
  rules_2018    rules v1c grounded on the 2018 calibration half (as transfer2018.py) - comparator and R0 gate
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from v2 import config as C
from v2 import lofo
from v2 import tier2_mlp as T2
from v2.baseline_gbm import build_matrix
from v2.stage3_autoencoder import fit_scaler, transform
from v2.stage4_rules import (CALIBRATED, RULE_SETS, STAGE4_DIR, benign_percentile,
                             rank_score_with_random_ties, rule_truths)
from v2.transfer2018 import BEACON18, FLOWS18, WIN18, _metrics

OUT = os.path.join(C.RESULTS_DIR, "tier5")
SYSTEMS = ("ref", "ltn_w1", "ltn_w5", "aug_w1", "ltn_w1_local", "aug_w1_local")
SPEC = {"ref": ("ref", 1.0, None), "ltn_w1": ("ltn_rules", 1.0, "src"), "ltn_w5": ("ltn_rules", 5.0, "src"),
        "aug_w1": ("augment", 1.0, "src"), "ltn_w1_local": ("ltn_rules", 1.0, "local"),
        "aug_w1_local": ("augment", 1.0, "local")}
LOCAL_BENIGN_SAMPLE = 500_000
CAL_SPLIT_SEED = 2018


def predict_logit(model, Z, idx, device):
    """Amendment 1 (2026-10-15, after the first run): score on the logit, not the float32 sigmoid. The sigmoid
    saturates at exactly 1.0, so on 2018 more than 5 % of benign calibration flows tied at the top score and the
    strict '>' threshold test alerted on nothing (achieved FPR 0.000 at 1 % and 5 %). The logit is a monotone
    transform of the same output, so models and rankings are unchanged; only the ties disappear."""
    import torch
    out = np.empty(len(idx), np.float32)
    with torch.no_grad():
        for i in range(0, len(idx), 262144):
            out[i:i + 262144] = model(torch.from_numpy(Z[idx[i:i + 262144]]).to(device)).cpu().numpy()
    return out


def incident_rows(system, cat, seed, s, ho, t1, src, lab):
    d = pd.DataFrame({"host": src[ho], "label": lab[ho], "hit": s[ho] > t1})
    g = d.groupby(["host", "label"]).agg(flows=("hit", "size"), hits=("hit", "sum")).reset_index()
    g["recall"] = g["hits"] / g["flows"]
    g.insert(0, "seed", seed); g.insert(0, "category", cat); g.insert(0, "system", system)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--systems", nargs="*", default=list(SYSTEMS) + ["rules_2018"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    seeds = args.seeds or C.SEEDS
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rules = RULE_SETS["v1c"]

    df17, _ = lofo.load_flows()
    X17, names, _ = build_matrix(df17, ["flow", "window"], C.DEFAULT_DROP)
    y17 = (df17["family"].astype(str).to_numpy() != "BENIGN").astype(np.int8)
    cat17 = df17["category"].astype(str).to_numpy()
    el17 = df17["eligible"].to_numpy()

    df18 = pd.read_parquet(FLOWS18)
    win18 = pd.read_parquet(WIN18)
    bea18 = pd.read_parquet(BEACON18)
    nf = [c for c in names if c in df18.columns]
    X18 = np.hstack([df18[nf].to_numpy(np.float32), win18[[c for c in names if c not in nf]].to_numpy(np.float32)])
    assert X18.shape[1] == X17.shape[1], "2018 feature matrix does not match 2017"
    fam18 = df18["family"].astype(str).to_numpy()
    cat18 = df18["category"].astype(str).to_numpy()
    el18 = df18["eligible"].to_numpy()
    half = df18["benign_half"].astype(str).to_numpy()
    src18 = df18["src_ip"].astype(str).to_numpy()
    lab18 = df18["label"].astype(str).to_numpy()
    cal = np.flatnonzero(el18 & (fam18 == "BENIGN") & (half == "calib"))
    ben = np.flatnonzero(el18 & (fam18 == "BENIGN") & (half == "test"))
    perm = np.random.default_rng(CAL_SPLIT_SEED).permutation(cal)
    cal_ground, cal_thr = np.sort(perm[: len(cal) // 2]), np.sort(perm[len(cal) // 2:])
    cats = [c for c in lofo.heldout_units("category") if (el18 & (cat18 == c)).sum() >= C.MIN_FAMILY_N]
    if args.categories:
        cats = [c for c in cats if c in args.categories]
    feats_rules18 = pd.concat([win18, bea18], axis=1)
    print(f"[tier5] device {device} | 2017 eligible {int(el17.sum()):,} | 2018 benign calib {len(cal):,} "
          f"(grounding {len(cal_ground):,} / thresholds {len(cal_thr):,}) / test {len(ben):,} | categories {cats} "
          f"| systems {args.systems}")

    rows, inc = [], []
    for seed in seeds:
        sp = df17[f"split_s{seed}"].to_numpy()
        # ---- comparator and gate: rules v1c grounded on 2018 calibration (identical to transfer2018.py)
        if "rules_2018" in args.systems:
            T, _ = rule_truths(rules, feats_rules18, cal)
            T = T.to_numpy()
            if "v1c" in CALIBRATED:
                T = np.stack([benign_percentile(np.sort(T[cal, j]), T[:, j]) for j in range(T.shape[1])], axis=1)
            s_rules = rank_score_with_random_ties(T.max(axis=1), seed)
        R17 = None
        need_points = any(SPEC[s][2] in ("src", "local") for s in args.systems if s in SPEC)
        if need_points:      # both groundings share the 2017 real rule-region flows
            R17 = pd.read_parquet(os.path.join(STAGE4_DIR, f"rules_v1c_final_s{seed}.parquet"))[list(rules)].to_numpy()
        for c in cats:
            t0 = time.time()
            rng = np.random.default_rng(seed)
            keep = el17 & (cat17 != c)
            tr, va = np.flatnonzero(keep & (sp == 0)), np.flatnonzero(keep & (sp == 1))
            ben_tr = tr[y17[tr] == 0]
            if len(ben_tr) > T2.TRAIN_BENIGN_CAP:
                keep_b = np.sort(rng.choice(ben_tr, T2.TRAIN_BENIGN_CAP, replace=False))
                tr = np.sort(np.r_[keep_b, tr[y17[tr] == 1]])
                ben_tr = keep_b
            med, scale = fit_scaler(X17[ben_tr])
            Z17 = transform(X17, med, scale)
            Z18 = transform(X18, med, scale)
            ho = np.flatnonzero(el18 & (cat18 == c))
            sets, counts = {}, {}
            real_pts = {}
            if need_points:
                # the 2017 real rule-region flows (any label), shared by both groundings
                nb_real = 0
                for j, r in enumerate(rules):
                    real = tr[R17[tr, j] >= 0.99]
                    nb_real += int((y17[real] == 0).sum())
                    real_pts[r] = Z17[real]
                counts["src"] = counts["local"] = nb_real
                # 2017 synthetic draws come first, so the src points are identical to the unpatched version
                ref_vals = {pr[1]: X17[ben_tr, names.index(pr[1])] for pl in rules.values() for pr in pl}
                synth = T2.synthetic_rule_points(X17, names, ben_tr, rules, ref_vals, rng)
                sets["src"] = {r: np.vstack([real_pts[r], transform(synth[r], med, scale)]).astype(np.float32)
                               for r in rules}
            if any(SPEC[s][2] == "local" for s in args.systems if s in SPEC):
                # same real points, synthetic points re-grounded on the 2018 GROUNDING part of the calibration half
                lrng = np.random.default_rng(seed + 5000)
                cal_s = np.sort(lrng.choice(cal_ground, min(LOCAL_BENIGN_SAMPLE, len(cal_ground)), replace=False))
                ref18 = {pr[1]: X18[cal_s, names.index(pr[1])] for pl in rules.values() for pr in pl}
                synth18 = T2.synthetic_rule_points(X18, names, cal_s, rules, ref18, lrng)
                sets["local"] = {r: np.vstack([real_pts[r], transform(synth18[r], med, scale)]).astype(np.float32)
                                 for r in rules}
            for system in args.systems:
                if system == "rules_2018":
                    s = s_rules
                else:
                    mode, w, kind = SPEC[system]
                    T2.AXIOM_WEIGHT = w
                    model, _ = T2.train_mode(mode, Z17, y17, cat17, tr, va, seed, device, sets.get(kind))
                    s = np.full(len(X18), np.nan, dtype=np.float32)
                    idx = np.r_[cal, ben, ho]
                    s[idx] = predict_logit(model, Z18, idx, device)       # Amendment 1
                    del model
                # rules: full calibration half (R0 = Tier 1); neural systems: the threshold part only
                r, t1 = _metrics(s[cal] if system == "rules_2018" else s[cal_thr], s[ben], s[ho])
                r.update({"system": system, "category": c, "seed": seed, "n": int(len(ho)),
                          "sr_real_benign": counts.get(SPEC.get(system, (0, 0, None))[2], 0)})
                rows.append(r)
                inc.append(incident_rows(system, c, seed, s, ho, t1, src18, lab18))
                print(f"seed {seed:>4} | 2018 {c:<11s} | {system:<13s} recall@1% {r['recall@1%']:.3f} "
                      f"fpr@1% {r['fpr@1%']:.4f}")
            T2.AXIOM_WEIGHT = 1.0
            del Z17, Z18
            print(f"   seed {seed} {c}: {time.time() - t0:.0f}s")
    os.makedirs(OUT, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, f"nesy2018{tag}.csv"), index=False)
    pd.concat(inc, ignore_index=True).to_csv(os.path.join(OUT, f"nesy2018_incidents{tag}.csv"), index=False)
    pd.set_option("display.width", 220)
    piv = out.pivot_table(index="system", columns="category", values="recall@1%", aggfunc="mean")
    piv["macro"] = out.groupby(["system", "seed"])["recall@1%"].mean().groupby("system").mean()
    piv["fpr"] = out.groupby("system")["fpr@1%"].mean()
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
