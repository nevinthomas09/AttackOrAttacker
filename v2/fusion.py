"""
fusion.py - combine detectors on a common benign-calibrated scale (no zero-days needed).

Run:  python -m v2.fusion <name A> <name B> [<name C> ...] [--out NAME]
      e.g. python -m v2.fusion gbm_flow_category_bal gbm_flow+window_category ae_flow+window_category

How it works, per (held-out unit, seed):
  1. Validation benign flows are split in half (deterministically):
       calibration half -> turns each detector's score into a p-value
       threshold half   -> sets the fused alert threshold at the target FPR
  2. Each detector's score becomes a conformal p-value:
       p = share of calibration benign flows scoring at least as high.
     Small p = "rarer than almost all normal traffic, for THIS detector".
  3. Fused score = -log10( min(1, k * min_p) )   (Bonferroni over k detectors).
     A flow alerts if ANY detector finds it rare enough; there are no weights to fit,
     so the fused model never needs zero-day examples.

Every input must come from the same leave-one-out protocol (same level and seeds).
Outputs: results/<out>.csv and results/scores/<out>/*.npz (readable by diag_by_source).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from v2 import config as C
from v2 import lofo


def fused_score(channels, key, calib_mask):
    """channels: list of npz dicts; key: which score array to fuse."""
    k = len(channels)
    pmin = None
    for z in channels:
        cal = z["s_val_benign"][calib_mask]
        p = lofo.conformal_pvalues(z[key], cal)
        pmin = p if pmin is None else np.minimum(pmin, p)
    return -np.log10(np.minimum(1.0, k * pmin))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if len(args.inputs) < 2:
        raise SystemExit("need at least two detectors to fuse")
    out = args.out or "fuse__" + "__".join(args.inputs)

    first = sorted(glob.glob(os.path.join(C.RESULTS_DIR, "scores", args.inputs[0], "*.npz")))
    if not first:
        raise SystemExit(f"no scores for {args.inputs[0]}")
    level = pd.read_csv(os.path.join(C.RESULTS_DIR, f"{args.inputs[0]}.csv"))["level"].iloc[0]
    print(f"[fusion] {out}\n[fusion] level={level} | inputs: {args.inputs}")

    rows = []
    for f0 in first:
        base = os.path.basename(f0)
        zs = []
        for name in args.inputs:
            path = os.path.join(C.RESULTS_DIR, "scores", name, base)
            if not os.path.exists(path):
                raise SystemExit(f"{name} has no {base} - run it with the same seeds/level")
            z = dict(np.load(path, allow_pickle=True))
            if z.get("idx_val_benign") is None or z["idx_val_benign"].ndim == 0:
                raise SystemExit(f"{name} was run with old code (no validation scores saved) - rerun it")
            zs.append(z)
        for z in zs[1:]:
            for key in ("idx_val_benign", "idx_test_benign", "idx_heldout", "idx_known_attack"):
                if not np.array_equal(z[key], zs[0][key]):
                    raise SystemExit(f"index mismatch in {key} for {base}: inputs use different protocols")

        n_val = len(zs[0]["idx_val_benign"])
        perm = np.random.default_rng(12345).permutation(n_val)
        calib = np.zeros(n_val, bool)
        calib[perm[: n_val // 2]] = True
        thr_half = ~calib

        s_val = fused_score(zs, "s_val_benign", calib)[thr_half]
        s_ben = fused_score(zs, "s_test_benign", calib)
        s_ho = fused_score(zs, "s_heldout", calib)
        s_kn = fused_score(zs, "s_known_attack", calib)

        unit = base.rsplit("_s", 1)[0].replace("_", " ")
        seed = int(base.rsplit("_s", 1)[1].split(".")[0])
        row = lofo.evaluate_fold(out, unit, seed, s_val, s_ben, s_ho, s_kn, level)
        thr = lofo.thresholds_from_benign(s_val)
        ix = {"val_benign": zs[0]["idx_val_benign"][thr_half], "test_benign": zs[0]["idx_test_benign"],
              "test_heldout": zs[0]["idx_heldout"], "test_known_attack": zs[0]["idx_known_attack"]}
        lofo.save_fold_scores(lofo.score_path(out, unit, seed), ix, s_val, s_ben, s_ho, s_kn, thr)

        # which detector fired first on the held-out flows (at the 1% threshold)
        t1 = thr[C.PRIMARY_FPR]
        hit = s_ho > t1
        who = []
        for name, z in zip(args.inputs, zs):
            p = lofo.conformal_pvalues(z["s_heldout"], z["s_val_benign"][calib])
            who.append((-np.log10(np.minimum(1.0, len(zs) * p)) > t1) & hit)
        credit = " | ".join(f"{n.split('_category')[0]}: {w.mean():.2f}" for n, w in zip(args.inputs, who))
        row["credit"] = credit
        rows.append(row)
        print(f"seed {seed:>3} | held out {unit:<18s} n={row['n_heldout']:>7,d} | "
              f"recall@0.1/1/5% {row['recall@0.1%']:.3f}/{row['recall@1%']:.3f}/{row['recall@5%']:.3f} | "
              f"fpr@1% {row['fpr@1%']:.4f} | fired by -> {credit}")

    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(C.RESULTS_DIR, f"{out}.csv"), index=False)
    lofo.print_summary(rows)
    print(f"\nsaved -> {os.path.join(C.RESULTS_DIR, out + '.csv')}")


if __name__ == "__main__":
    main()
