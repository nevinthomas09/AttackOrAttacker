"""
lofo.py - leave-one-out folds and the shared evaluation harness used by every model.

Two levels:
  level="category"  hold out a whole behaviour (DoS, BruteForce, Web, Bot, Scan).
                    This is the main unseen-category test.
  level="family"    hold out one variant (e.g. DoS Hulk) while its siblings train.
                    Measures variant generalisation, reported as secondary.

Protocol for held-out unit H and seed s (fixed, do not change per model):
  train = eligible, unit != H, split_s == train
  val   = eligible, unit != H, split_s == val      (thresholds come ONLY from val BENIGN)
  test  = eligible, unit != H, split_s == test     (known attacks + benign)
          + every eligible flow of H                (the zero-day)

Headline: recall on H at 1% FPR. Also PR-AUC (with chance level), ROC-AUC,
achieved test-benign FPR, and known-attack recall at the same threshold.
Scores must be "higher = more attack-like".
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from v2 import config as C

LEVEL_COLUMN = {"family": "family", "category": "category"}


# ---------------------------------------------------------------- data
def load_flows(columns=None):
    df = pd.read_parquet(C.FLOWS_PARQUET, columns=columns)
    with open(C.FEATURES_JSON) as fh:
        features = json.load(fh)["features"]
    return df, features


def load_flows_features():
    with open(C.FEATURES_JSON) as fh:
        return json.load(fh)["features"]


def heldout_units(level="category"):
    with open(C.STAGE1_REPORT) as fh:
        rep = json.load(fh)
    return rep["lofo_categories"] if level == "category" else rep["lofo_families"]


def lofo_families():
    """Backward-compatible alias."""
    return heldout_units("family")


def select_features(features, drop=None):
    """Remove named feature groups (config.FEATURE_GROUPS) from the feature list."""
    if not drop:
        return list(features), []
    removed = []
    for g in drop:
        if g not in C.FEATURE_GROUPS:
            raise ValueError(f"unknown feature group {g!r}; known: {list(C.FEATURE_GROUPS)}")
        hit = [f for f in C.FEATURE_GROUPS[g] if f in features]
        if not hit:
            raise ValueError(f"feature group {g!r} matched no columns; check names in config.FEATURE_GROUPS")
        removed += hit
    return [f for f in features if f not in removed], removed


_SRC_CACHE = {}


def _src(df):
    key = id(df)
    if key not in _SRC_CACHE:
        _SRC_CACHE.clear()
        _SRC_CACHE[key] = df["src_ip"].astype(str).to_numpy()
    return _SRC_CACHE[key]


def split_column(seed, split="tuple"):
    if split not in C.SPLIT_MODES:
        raise ValueError(f"unknown split {split!r}")
    return {"tuple": f"split_s{seed}", "hostbenign": f"split_hb_s{seed}", "hostbalanced": f"split_hbb_s{seed}"}[split]


def variant_suffix(split="tuple", host_disjoint=False):
    return {"tuple": "", "hostbenign": "_hb", "hostbalanced": "_hbb"}[split] + ("_hd" if host_disjoint else "")


def fold_indices(df, heldout, seed, level="category", split="tuple", host_disjoint=False):
    """Row indices for one (held-out unit, seed) fold.

    host_disjoint: also remove from train/val EVERY flow (any label) whose source host sent
    any flow of the held-out unit. Detection must then generalise from other machines, so
    a detector cannot succeed by recognising the attacker's host.
    """
    sp = df[split_column(seed, split)].to_numpy()
    el = df["eligible"].to_numpy()
    unit = df[LEVEL_COLUMN[level]].astype(str).to_numpy()
    fam = df["family"].astype(str).to_numpy()
    is_h = unit == heldout
    known = el & ~is_h
    fit = known.copy()
    blocked_hosts = []
    if host_disjoint:
        src = _src(df)
        blocked_hosts = sorted(np.unique(src[el & is_h]).tolist())
        fit &= ~np.isin(src, blocked_hosts)
    test_known = np.flatnonzero(known & (sp == 2))
    val = np.flatnonzero(fit & (sp == 1))
    return {
        "blocked_hosts": blocked_hosts,
        "train": np.flatnonzero(fit & (sp == 0)),
        "val": val,
        "val_benign": val[fam[val] == "BENIGN"],
        "test_known": test_known,
        "test_benign": test_known[fam[test_known] == "BENIGN"],
        "test_known_attack": test_known[fam[test_known] != "BENIGN"],
        "test_heldout": np.flatnonzero(el & is_h),
    }


# ---------------------------------------------------------------- calibration
def thresholds_from_benign(val_benign_scores, fprs=None):
    """Score threshold per target FPR; alert if score > threshold."""
    fprs = fprs or C.FPR_TARGETS
    v = np.asarray(val_benign_scores, dtype=np.float64)
    return {f: float(np.quantile(v, 1.0 - f, method="higher")) for f in fprs}


def conformal_pvalues(scores, calib_benign_scores):
    """p = fraction of benign calibration scores >= score (small p = anomalous)."""
    cal = np.sort(np.asarray(calib_benign_scores, dtype=np.float64))
    n = len(cal)
    ge = n - np.searchsorted(cal, np.asarray(scores, dtype=np.float64), side="left")
    return (1.0 + ge) / (n + 1.0)


# ---------------------------------------------------------------- metrics
def _tag(f):
    return f"{f * 100:g}%"


def fold_metrics(s_benign, s_heldout, s_known_attack, thr):
    s_benign = np.asarray(s_benign, dtype=np.float64)
    s_heldout = np.asarray(s_heldout, dtype=np.float64)
    y = np.r_[np.zeros(len(s_benign)), np.ones(len(s_heldout))]
    s = np.r_[s_benign, s_heldout]
    out = {
        "n_heldout": int(len(s_heldout)),
        "n_test_benign": int(len(s_benign)),
        "pr_auc": float(average_precision_score(y, s)),
        "pr_chance": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, s)),
    }
    out["pr_lift"] = out["pr_auc"] / out["pr_chance"]
    for f, t in thr.items():
        out[f"recall@{_tag(f)}"] = float((s_heldout > t).mean())
        out[f"fpr@{_tag(f)}"] = float((s_benign > t).mean())
        if s_known_attack is not None and len(s_known_attack):
            out[f"known_recall@{_tag(f)}"] = float((np.asarray(s_known_attack) > t).mean())
    return out


def evaluate_fold(model_name, heldout, seed, s_val_benign, s_test_benign, s_heldout,
                  s_known_attack=None, level="category"):
    thr = thresholds_from_benign(s_val_benign)
    row = {"model": model_name, "level": level, "heldout": heldout, "seed": seed}
    row.update(fold_metrics(s_test_benign, s_heldout, s_known_attack, thr))
    return row


def save_fold_scores(path, ix, s_val_benign, s_test_benign, s_heldout, s_known_attack, thr):
    """One npz per (model, held-out unit, seed). Shared by every model so fusion and
    diag_by_source can read any of them."""
    val_benign = ix["val_benign"] if "val_benign" in ix else None
    np.savez_compressed(
        path,
        idx_val_benign=val_benign, s_val_benign=np.asarray(s_val_benign, np.float32),
        idx_test_benign=ix["test_benign"], s_test_benign=np.asarray(s_test_benign, np.float32),
        idx_heldout=ix["test_heldout"], s_heldout=np.asarray(s_heldout, np.float32),
        idx_known_attack=ix["test_known_attack"], s_known_attack=np.asarray(s_known_attack, np.float32),
        fprs=np.array(list(thr.keys())), thresholds=np.array(list(thr.values())))


def score_path(name, unit, seed):
    import os
    d = os.path.join(C.RESULTS_DIR, "scores", name)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{unit.replace(' ', '_')}_s{seed}.npz")


def summarize(rows, metric=None):
    """Per-unit mean±std over seeds, plus macro (mean over held-out units, per seed)."""
    metric = metric or f"recall@{_tag(C.PRIMARY_FPR)}"
    df = pd.DataFrame(rows)
    cols = [f"recall@{_tag(f)}" for f in C.FPR_TARGETS] + ["pr_auc", "pr_chance", f"fpr@{_tag(C.PRIMARY_FPR)}"]
    per_unit = df.groupby(["model", "heldout"])[cols].mean()
    macro_per_seed = df.groupby(["model", "seed"])[metric].mean()
    macro = macro_per_seed.groupby("model").agg(["mean", "std"])
    return per_unit, macro


def print_summary(rows, metric=None):
    metric = metric or f"recall@{_tag(C.PRIMARY_FPR)}"
    per_unit, macro = summarize(rows, metric)
    pd.set_option("display.width", 180)
    print("\nPer held-out unit (mean over seeds): recall at each FPR budget, PR-AUC vs chance, achieved FPR")
    print(per_unit.round(4).to_string())
    print(f"\nMacro {metric} across held-out units (mean ± std over seeds):")
    print(macro.round(4).to_string())
