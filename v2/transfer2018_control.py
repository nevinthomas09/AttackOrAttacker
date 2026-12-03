"""
transfer2018_control.py - fairness control for the claim "rules transfer better".

Run:  python -m v2.transfer2018_control --seeds 42 7 13
Needs: the 2017 Stage 1/2/2b outputs, transfer2018 prepare outputs, results/transfer2018.csv.

WHY: in transfer2018, the rules were GROUNDED on 2018 benign (every feature became a
percentile of the new network's normal traffic), while the autoencoder only had its
THRESHOLD recalibrated and kept 2017 feature scaling. This gives the autoencoder the
same access the rules had - 2018 benign traffic only, never an attack label:

  ae_2017_as_evaluated      reproduction of transfer2018's ae_flow+window (sanity check)
  ae_scaler_refit_2018      same 2017 weights, feature scaling refit on 2018 benign
  ae_retrained_2018         autoencoder trained from scratch on 2018 benign
  rules_v1c_grounded_2017   reverse control: rules grounded on 2017 benign (interpretation)
  rules_v2_grounded_2017    same, for v2

The 2018 benign CALIBRATION half is split 70 / 10 / 20: fit, early stopping, threshold.
The 2018 benign TEST half (where FPR is measured) is untouched, as before.

DECISION RULE (fixed before this was run):
  "Rules transfer better" is claimed only if rules_v1c's scenario-B macro recall@1%
  exceeds BOTH ae_scaler_refit_2018 and ae_retrained_2018. rules_v1c is the primary
  comparison (designed before any 2018 data); rules_v2 is reported alongside (post-hoc).
  All systems here are label-free, so scenario A and B are identical for them.
"""
import argparse
import os

import numpy as np
import pandas as pd

from v2 import config as C
from v2 import lofo
from v2.transfer2018 import BEACON18, FLOWS18, WIN18, _ae_score, _metrics

OUT = os.path.join(C.RESULTS_DIR, "transfer2018_control.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[42])
    args = ap.parse_args()

    import torch
    from v2.baseline_gbm import build_matrix
    from v2.stage2_windows import load_windows
    from v2.stage2b_beacon import load_beacon
    from v2.stage3_autoencoder import fit_scaler, train_ae, transform
    from v2.stage4_rules import (CALIBRATED, RULE_SETS, benign_percentile, rank_score_with_random_ties,
                                 rule_truths)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df17, _ = lofo.load_flows()
    X17w, nw, _ = build_matrix(df17, ["flow", "window"], C.DEFAULT_DROP)
    y17 = (df17["family"].astype(str).to_numpy() != "BENIGN").astype(np.int8)
    el17 = df17["eligible"].to_numpy()
    w17, _ = load_windows()
    feats17 = pd.concat([w17, load_beacon()], axis=1)
    del w17

    df18 = pd.read_parquet(FLOWS18)
    win18 = pd.read_parquet(WIN18)
    bea18 = pd.read_parquet(BEACON18)
    nf = [c for c in nw if c in df18.columns]
    X18w = np.hstack([df18[nf].to_numpy(np.float32), win18[[c for c in nw if c not in nf]].to_numpy(np.float32)])
    assert X18w.shape[1] == X17w.shape[1]
    feats18 = pd.concat([win18, bea18], axis=1)
    fam18 = df18["family"].astype(str).to_numpy()
    cat18 = df18["category"].astype(str).to_numpy()
    el18 = df18["eligible"].to_numpy()
    half = df18["benign_half"].astype(str).to_numpy()
    cal = np.flatnonzero(el18 & (fam18 == "BENIGN") & (half == "calib"))
    ben = np.flatnonzero(el18 & (fam18 == "BENIGN") & (half == "test"))
    cats = [c for c in lofo.heldout_units("category") if (el18 & (cat18 == c)).sum() >= C.MIN_FAMILY_N]

    perm = np.random.default_rng(2018).permutation(cal)
    n = len(perm)
    cal_fit, cal_es, cal_thr = np.sort(perm[: int(0.7 * n)]), np.sort(perm[int(0.7 * n): int(0.8 * n)]), \
        np.sort(perm[int(0.8 * n):])
    print(f"[control] device={device} | 2018 benign calib split: fit {len(cal_fit):,} / early-stop "
          f"{len(cal_es):,} / threshold {len(cal_thr):,} | test benign {len(ben):,} | categories {cats}")

    rows = []
    for seed in args.seeds:
        sp = df17[f"split_s{seed}"].to_numpy()
        va_ben17 = np.flatnonzero(el17 & (y17 == 0) & (sp == 1))
        tr_b = np.flatnonzero(el17 & (y17 == 0) & (sp == 0))
        tr_b = np.sort(np.random.default_rng(seed).choice(tr_b, min(1_000_000, len(tr_b)), replace=False))

        # ---- 2017 autoencoder exactly as in transfer2018 (reproduction check)
        med17, sc17 = fit_scaler(X17w[tr_b])
        ae17 = train_ae(transform(X17w[tr_b], med17, sc17), transform(X17w[va_ben17], med17, sc17),
                        seed, device, 15, 16)
        systems = {"ae_2017_as_evaluated": (_ae_score(ae17, X18w, med17, sc17, device, transform), cal)}

        # ---- (a) same weights, feature scaling refit on 2018 benign
        med18, sc18 = fit_scaler(X18w[cal_fit])
        systems["ae_scaler_refit_2018"] = (_ae_score(ae17, X18w, med18, sc18, device, transform), cal_thr)

        # ---- (b) retrained on 2018 benign only
        ae18 = train_ae(transform(X18w[cal_fit], med18, sc18), transform(X18w[cal_es], med18, sc18),
                        seed, device, 15, 16)
        systems["ae_retrained_2018"] = (_ae_score(ae18, X18w, med18, sc18, device, transform), cal_thr)
        del ae17, ae18

        # ---- reverse control: rules grounded on 2017 benign instead of 2018
        ref17 = np.flatnonzero(el17 & (y17 == 0) & (sp == 0))
        ref17 = np.sort(np.random.default_rng(seed).choice(ref17, min(500_000, len(ref17)), replace=False))
        for v in ("v1c", "v2"):
            rules = RULE_SETS[v]
            cols = sorted({p[1] for pl in rules.values() for p in pl})
            F = pd.concat([feats17[cols].iloc[ref17], feats18[cols]], ignore_index=True)
            ref_idx = np.arange(len(ref17))
            T, _ = rule_truths(rules, F, ref_idx)
            T = T.to_numpy()
            if v in CALIBRATED:
                T = np.stack([benign_percentile(np.sort(T[ref_idx, j]), T[:, j]) for j in range(T.shape[1])], axis=1)
            T = T[len(ref17):]
            systems[f"rules_{v}_grounded_2017"] = (rank_score_with_random_ties(T.max(axis=1), seed), cal)
            del F

        for system, (s, thr_idx) in systems.items():
            for c in cats:
                ho = np.flatnonzero(el18 & (cat18 == c))
                r, _ = _metrics(s[thr_idx], s[ben], s[ho])
                r.update({"system": system, "category": c, "seed": seed, "n": int(len(ho))})
                rows.append(r)
        print(f"[control] seed {seed} done")

    out = pd.DataFrame(rows)
    front = ["system", "category", "seed", "n", "recall@0.1%", "recall@1%", "recall@5%", "fpr@1%", "pr_auc"]
    out = out[front + [c for c in out.columns if c not in front]]
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    out.to_csv(OUT, index=False)

    pd.set_option("display.width", 250)
    piv = out.pivot_table(index="system", columns="category", values="recall@1%", aggfunc="mean")
    piv["macro"] = piv.mean(axis=1)
    fpr = out.groupby("system")["fpr@1%"].mean()
    piv["fpr@1%"] = fpr
    print("\n[control] 2018, label-free systems, recall@1% (mean over seeds)")
    print(piv.round(3).to_string())

    # ---- reproduction check against transfer2018.csv
    t = pd.read_csv(os.path.join(C.RESULTS_DIR, "transfer2018.csv"))
    ref = t[(t.system == "ae_flow+window") & (t.scenario == "A") & t.seed.isin(args.seeds)]
    mine = out[out.system == "ae_2017_as_evaluated"]
    m = ref.merge(mine, on=["category", "seed"], suffixes=("_ref", "_ctl"))
    diff = (m["recall@1%_ref"] - m["recall@1%_ctl"]).abs().max() if len(m) else np.nan
    print(f"\n[control] reproduction of transfer2018 ae_flow+window: max |diff| recall@1% = {diff:.6f}"
          + ("  (OK)" if diff <= 1e-9 else "  (CHECK - differs from transfer2018)"))

    # ---- decision rule fixed in advance (scenario B)
    b = t[(t.scenario == "B") & t.seed.isin(args.seeds)]
    macro_b = lambda sysname: b[b.system == sysname].groupby("seed")["recall@1%"].mean().mean()
    r1c, r2 = macro_b("rules_v1c"), macro_b("rules_v2")
    a_refit, a_re = piv.loc["ae_scaler_refit_2018", "macro"], piv.loc["ae_retrained_2018", "macro"]
    verdict = "SUPPORTED" if r1c > max(a_refit, a_re) else "NOT supported"
    print(f"\n[control] DECISION RULE: scenario-B macro  rules_v1c {r1c:.3f} | rules_v2 {r2:.3f} (post-hoc) | "
          f"ae_scaler_refit_2018 {a_refit:.3f} | ae_retrained_2018 {a_re:.3f}")
    print(f"[control] 'rules transfer better' -> {verdict}")
    g17 = piv.loc["rules_v1c_grounded_2017", "macro"]
    print(f"[control] interpretation: rules_v1c grounded on 2017 benign = {g17:.3f} vs grounded on 2018 = {r1c:.3f} "
          f"(how much of the rules' transfer comes from local grounding)")
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
