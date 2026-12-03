"""
stage2_windows.py - causal host-window features (the cross-flow view).

Run:  python -m v2.stage2_windows

Why: scans, brute force and C2 beaconing are patterns ACROSS flows. A per-flow
model sees one row at a time and cannot see "this host touched 400 ports in a
minute" or "this host calls the same server every 30 s". These features can.

Causal: every value for flow i uses only flows with timestamp <= t_i (past and
present, never future). Computed over ALL flows in the table (including
duplicates and attempted flows), because those are real traffic on the wire.
IP addresses are used only to group flows; they never become features.

Features (W = window in seconds):
  source host (group = src_ip), W in {60, 600}
    src_n_W          flows started by this host
    src_uports_W     distinct destination ports
    src_uhosts_W     distinct destination hosts
    src_portratio_W  distinct ports / flows       (scan: ~1, normal: small)
    src_fail_W       share of flows with no reply payload (failed / probing)
    src_rst_W        share of flows with a RST
    src_lbytes_mean_W, src_lbytes_std_W   log fwd bytes: size + size regularity
  conversation (group = src_ip, dst_ip, dst_port), W = 600
    pair_n_600       repeats of this exact conversation
    pair_frac_600    pair_n / src_n            (share of the host's activity)
    pair_iat_mean_600, pair_iat_cv_600   gap between repeats; low CV = beaconing
  destination host (group = dst_ip), W = 60
    dst_n_60         flows arriving at this host
    dst_usrc_60      distinct sources hitting it (DDoS: many)
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

from v2 import config as C

STAGE2_DIR = os.path.join(C.WORK_DIR, "stage2")
WINDOWS_PARQUET = os.path.join(STAGE2_DIR, "windows.parquet")
WINDOWS_JSON = os.path.join(STAGE2_DIR, "window_features.json")


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _col(df, *candidates):
    """Find a column by normalised name (column names differ across CIC releases)."""
    lookup = {_norm(c): c for c in df.columns}
    for cand in candidates:
        if _norm(cand) in lookup:
            return lookup[_norm(cand)]
    sys.exit(f"[stage2] none of {candidates} found in flow table")


@njit(cache=True)
def _roll(t, grp, ca, na, cb, nb, x, W):
    """Sliding causal window over rows sorted by (grp, t).

    For each row i: count of rows in (t_i - W, t_i] of the same group, distinct
    values of ca and cb in that window, and per-column sums / sums of squares of x.
    """
    n, k = x.shape
    cnt = np.zeros(n, np.float64)
    da = np.zeros(n, np.float64)
    db = np.zeros(n, np.float64)
    sx = np.zeros((n, k), np.float64)
    sxx = np.zeros((n, k), np.float64)
    count_a = np.zeros(na, np.int64)
    count_b = np.zeros(nb, np.int64)
    s = np.zeros(k, np.float64)
    ss = np.zeros(k, np.float64)
    cur_a = 0
    cur_b = 0
    left = 0
    for i in range(n):
        if i > 0 and grp[i] != grp[i - 1]:
            for j in range(left, i):          # drain the previous group
                count_a[ca[j]] -= 1
                count_b[cb[j]] -= 1
            cur_a = 0
            cur_b = 0
            s[:] = 0.0
            ss[:] = 0.0
            left = i
        # add row i
        if count_a[ca[i]] == 0:
            cur_a += 1
        count_a[ca[i]] += 1
        if count_b[cb[i]] == 0:
            cur_b += 1
        count_b[cb[i]] += 1
        for c in range(k):
            s[c] += x[i, c]
            ss[c] += x[i, c] * x[i, c]
        # evict rows older than W
        while t[i] - t[left] > W:
            count_a[ca[left]] -= 1
            if count_a[ca[left]] == 0:
                cur_a -= 1
            count_b[cb[left]] -= 1
            if count_b[cb[left]] == 0:
                cur_b -= 1
            for c in range(k):
                s[c] -= x[left, c]
                ss[c] -= x[left, c] * x[left, c]
            left += 1
        cnt[i] = i - left + 1
        da[i] = cur_a
        db[i] = cur_b
        for c in range(k):
            sx[i, c] = s[c]
            sxx[i, c] = ss[c]
    return cnt, da, db, sx, sxx


def _codes(series):
    codes, uniq = pd.factorize(series, sort=False)
    return codes.astype(np.int64), max(len(uniq), 1)


def _group_codes(df, cols):
    """Integer group id for combinations of columns, without building per-row Python
    tuples (a MultiIndex over tens of millions of rows exhausts memory). Codes are
    re-compressed after each column so they never overflow."""
    code = np.zeros(len(df), np.int64)
    for c in cols:
        k, uniq = pd.factorize(df[c], sort=False)
        code = code * max(len(uniq), 1) + k.astype(np.int64)
        code, _ = pd.factorize(code, sort=False)
        code = code.astype(np.int64)
    return code, int(code.max()) + 1 if len(code) else 1


def rolling(t, group_cols, df, a=None, b=None, x=None, W=60.0):
    """Run _roll for one grouping; returns arrays in ORIGINAL row order."""
    n = len(t)
    grp, _ = _group_codes(df, group_cols)
    order = np.lexsort((t, grp))
    ca, na = _codes(df[a]) if a else (np.zeros(n, np.int64), 1)
    cb, nb = _codes(df[b]) if b else (np.zeros(n, np.int64), 1)
    xx = np.zeros((n, 1)) if x is None else np.ascontiguousarray(x, dtype=np.float64)
    cnt, da, db, sx, sxx = _roll(t[order], grp[order], ca[order], na, cb[order], nb, xx[order], float(W))
    inv = np.empty(n, np.int64)
    inv[order] = np.arange(n)
    return cnt[inv], da[inv], db[inv], sx[inv], sxx[inv]


def _std(s, ss, n):
    var = np.maximum(ss / n - (s / n) ** 2, 0.0)
    return np.sqrt(var)


def compute_window_features(df, t, fail, rst, lbytes, verbose=True):
    """The 22 causal window features. df needs columns src_ip, dst_ip, dst_port (any
    hashable dtype); t in seconds; fail/rst/lbytes per flow. Shared by 2017 and 2018."""
    out = {}
    # ---- source host
    xs = np.c_[fail, rst, lbytes]
    for W in (60, 600):
        tw = time.time()
        n, up, uh, s, ss = rolling(t, ["src_ip"], df, a="dst_port", b="dst_ip", x=xs, W=W)
        out[f"src_n_{W}"] = n
        out[f"src_uports_{W}"] = up
        out[f"src_uhosts_{W}"] = uh
        out[f"src_portratio_{W}"] = up / n
        out[f"src_fail_{W}"] = s[:, 0] / n
        out[f"src_rst_{W}"] = s[:, 1] / n
        out[f"src_lbytes_mean_{W}"] = s[:, 2] / n
        out[f"src_lbytes_std_{W}"] = _std(s[:, 2], ss[:, 2], n)
        if verbose:
            print(f"[windows] source-host window {W}s done ({time.time() - tw:.0f}s)")

    # ---- conversation (beaconing): IAT between repeats of the same (src, dst, port)
    tw = time.time()
    pair_cols = ["src_ip", "dst_ip", "dst_port"]
    pgrp, _ = _group_codes(df, pair_cols)
    order = np.lexsort((t, pgrp))
    ts_sorted, g_sorted = t[order], pgrp[order]
    iat_sorted = np.r_[0.0, np.diff(ts_sorted)]
    iat_sorted[np.r_[True, g_sorted[1:] != g_sorted[:-1]]] = 0.0      # first flow of a pair
    iat = np.empty_like(iat_sorted)
    iat[order] = iat_sorted
    n, _, _, s, ss = rolling(t, pair_cols, df, x=iat[:, None], W=600)
    m = np.maximum(n - 1, 1)                                  # gaps exclude the first flow in window
    iat_mean = s[:, 0] / m
    iat_std = _std(s[:, 0], ss[:, 0], m)
    enough = n >= 3
    out["pair_n_600"] = n
    out["pair_frac_600"] = n / out["src_n_600"]
    out["pair_iat_mean_600"] = np.where(enough, iat_mean, -1.0)
    out["pair_iat_cv_600"] = np.where(enough & (iat_mean > 0), iat_std / np.maximum(iat_mean, 1e-9), -1.0)
    if verbose:
        print(f"[windows] conversation window done ({time.time() - tw:.0f}s)")

    # ---- destination host
    tw = time.time()
    n, us, _, _, _ = rolling(t, ["dst_ip"], df, a="src_ip", W=60)
    out["dst_n_60"] = n
    out["dst_usrc_60"] = us
    if verbose:
        print(f"[windows] destination-host window done ({time.time() - tw:.0f}s)")
    win = pd.DataFrame(out).astype(np.float32)
    assert np.isfinite(win.to_numpy()).all(), "non-finite window feature"
    return win


def main():
    t0 = time.time()
    os.makedirs(STAGE2_DIR, exist_ok=True)
    import pyarrow.parquet as pq
    head = pd.DataFrame(columns=pq.read_schema(C.FLOWS_PARQUET).names)
    c_bwd = _col(head, "Total Length of Bwd Packet", "Total Length of Bwd Packets", "TotLen Bwd Pkts")
    c_fwd = _col(head, "Total Length of Fwd Packet", "Total Length of Fwd Packets", "TotLen Fwd Pkts")
    c_rf = _col(head, "Fwd RST Flags")
    c_rb = _col(head, "Bwd RST Flags")
    cols = ["src_ip", "dst_ip", "dst_port", "ts", c_bwd, c_fwd, c_rf, c_rb]
    df = pd.read_parquet(C.FLOWS_PARQUET, columns=cols)
    print(f"[stage2] {len(df):,} flows loaded in {time.time() - t0:.0f}s")

    t = (df["ts"].astype("int64").to_numpy() / 1e9).astype(np.float64)
    fail = (df[c_bwd].to_numpy() <= 0).astype(np.float64)
    rst = ((df[c_rf].to_numpy() > 0) | (df[c_rb].to_numpy() > 0)).astype(np.float64)
    lbytes = np.log1p(np.maximum(df[c_fwd].to_numpy(dtype=np.float64), 0.0))
    win = compute_window_features(df, t, fail, rst, lbytes)
    win.to_parquet(WINDOWS_PARQUET, index=False)
    with open(WINDOWS_JSON, "w") as fh:
        json.dump({"features": list(win.columns)}, fh, indent=2)

    lab = pd.read_parquet(C.FLOWS_PARQUET, columns=["category", "eligible"])
    cat = lab["category"].astype(str).to_numpy()
    el = lab["eligible"].to_numpy()
    view = win[el].assign(category=cat[el])
    show = ["src_n_60", "src_uports_60", "src_portratio_60", "src_fail_60", "pair_n_600",
            "pair_iat_cv_600", "dst_usrc_60"]
    pd.set_option("display.width", 200)
    print("\n[stage2] median window features per category (sanity check):")
    print(view.groupby("category")[show].median().round(3).to_string())

    # ---- spillover diagnostic (uses labels -> NEVER a feature)
    # For each attack flow: share of its 600 s source window made of flows from OTHER
    # attack categories. High values mean a held-out category's windows contain known
    # attacks from the same host, i.e. labels could leak through the window.
    attack_cats = sorted(set(cat) - {"BENIGN"})
    onehot = np.stack([(cat == c).astype(np.float64) for c in attack_cats], axis=1)
    n, _, _, s, _ = rolling(t, ["src_ip"], df, x=onehot, W=600)
    rows = []
    for j, c in enumerate(attack_cats):
        m = el & (cat == c)
        if not m.any():
            continue
        other = (s[m].sum(axis=1) - s[m, j]) / n[m]
        benign_share = 1.0 - s[m].sum(axis=1) / n[m]
        rows.append({"category": c, "flows": int(m.sum()),
                     "mean_other_attack_share": round(float(other.mean()), 4),
                     "pct_flows_with_any_other_attack": round(float((other > 0).mean() * 100), 2),
                     "mean_benign_share": round(float(benign_share.mean()), 4)})
    spill = pd.DataFrame(rows)
    print("\n[stage2] SPILLOVER CHECK (600 s source window; want other-attack share near 0):")
    print(spill.to_string(index=False))
    spill.to_csv(os.path.join(STAGE2_DIR, "spillover.csv"), index=False)
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    spill.to_csv(os.path.join(C.RESULTS_DIR, "stage2_spillover.csv"), index=False)
    print(f"\n[stage2] {win.shape[1]} window features -> {WINDOWS_PARQUET}")
    print(f"[stage2] done in {time.time() - t0:.0f}s")


def load_windows():
    win = pd.read_parquet(WINDOWS_PARQUET)
    with open(WINDOWS_JSON) as fh:
        names = json.load(fh)["features"]
    return win, names


if __name__ == "__main__":
    main()
