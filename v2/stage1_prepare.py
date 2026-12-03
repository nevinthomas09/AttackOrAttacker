"""
stage1_prepare.py - corrected CIC-IDS2017 CSVs  ->  one clean, time-sorted flow table.

Run:  python -m v2.stage1_prepare

What it does
  1. Reads every CSV under config.RAW_DIR (recursively), one file at a time.
  2. Normalises column names, separates metadata (IPs, ports, protocol, timestamp)
     from numeric model features, parses timestamps correctly.
  3. Maps raw labels to canonical families and flags "X - Attempted" flows.
  4. Flags exact duplicates and label conflicts (same features, different family).
  5. Assigns a grouped train/val/test split per seed, grouped by 5-tuple so
     near-identical connections can never sit on both sides of a split.
  6. Writes flows.parquet, features.json and stage1_report.json.

Nothing is deleted except rows whose features are NaN/inf. Everything else is
kept and flagged, because later window features need every real flow.
`eligible` marks the rows that may be used for training and evaluation.
"""
import glob
import json
import os
import re
import sys
import time
import zipfile

import numpy as np
import pandas as pd

from v2 import config as C

# ---------------------------------------------------------------- column handling
_META_ALIASES = {
    "src_ip": {"srcip", "sourceip"},
    "dst_ip": {"dstip", "destinationip"},
    "src_port": {"srcport", "sourceport"},
    "dst_port": {"dstport", "destinationport"},
    "proto": {"protocol"},
    "ts": {"timestamp"},
    "label": {"label"},
}
_NON_FEATURES = {"flowid", "id", "attemptedcategory", "unnamed0"}


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


_IDENTITY_PREFIXES = ("srcip", "dstip", "sourceip", "destinationip", "flowid", "timestamp")


def _split_columns(cols):
    """Find metadata columns; drop identifiers and anything derived from IPs/time
    (e.g. an 'Src IP dec' column), so host identity can never leak into features."""
    meta, drop = {}, []
    for c in cols:
        n = _norm(c)
        hit = [k for k, aliases in _META_ALIASES.items() if n in aliases]
        if hit and hit[0] not in meta:
            meta[hit[0]] = c
        elif n in _NON_FEATURES or n.startswith(_IDENTITY_PREFIXES):
            drop.append(c)
    missing = [k for k in _META_ALIASES if k not in meta]
    if missing:
        sys.exit(f"[stage1] required columns not found: {missing}. Columns seen: {list(cols)[:12]}...")
    return meta, drop


# ---------------------------------------------------------------- labels
_ATTEMPTED_RE = re.compile(r"\s*-\s*attempted\s*$", re.I)
# order matters: first match wins
_FAMILY_RULES = [
    ("benign", "BENIGN"),
    # Engelen's "Infiltration - Portscan" is a port scan from the infected host:
    # same behaviour as PortScan, so it must be held out WITH PortScan.
    ("portscan", "PortScan"),
    ("port scan", "PortScan"),
    ("infiltration", "Infiltration"),
    ("ddos", "DDoS"),
    ("hulk", "DoS Hulk"),
    ("goldeneye", "DoS GoldenEye"),
    ("slowloris", "DoS slowloris"),
    ("slowhttptest", "DoS Slowhttptest"),
    ("ftp", "FTP-Patator"),
    ("ssh", "SSH-Patator"),
    ("web attack", "Web"),
    ("xss", "Web"),
    ("sql", "Web"),
    ("brute force", "Web"),
    ("heartbleed", "Heartbleed"),
    ("bot", "Bot"),
]


def _canon(labels):
    """raw label strings -> (clean label, family, attempted flag)."""
    raw = pd.Series(labels, dtype="string").fillna("").str.strip()
    raw = raw.str.replace("\ufffd", "-", regex=False).str.replace("\x96", "-", regex=False)
    attempted = raw.str.contains(_ATTEMPTED_RE).to_numpy()
    clean = raw.str.replace(_ATTEMPTED_RE, "", regex=True).str.strip()
    uniq = clean.unique()
    fam_map = {}
    unknown = []
    for u in uniq:
        low = str(u).lower()
        fam = next((f for key, f in _FAMILY_RULES if key in low), None)
        if fam is None:
            unknown.append(u)
        fam_map[u] = fam
    if unknown:
        sys.exit(f"[stage1] unrecognised labels: {unknown}. Add them to _FAMILY_RULES.")
    return clean.to_numpy(dtype=object), clean.map(fam_map).to_numpy(dtype=object), attempted


# ---------------------------------------------------------------- timestamps
_CAPTURE_DAYS = {3, 4, 5, 6, 7}  # 3-7 July 2017


def parse_timestamps(raw):
    """Robust CIC-IDS2017 timestamp parser. Call it once per file (formats can differ between files).

    Handles ISO timestamps and the original D/M/YYYY 12-hour-without-AM/PM format
    (hours 1-7 are afternoon in an 08:00-17:00 capture). Validates against the
    published 3-7 July 2017 capture window and fails loudly otherwise.
    """
    s = pd.Series(raw).astype(str).str.strip()
    t = None
    for fmt in ("ISO8601", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %I:%M %p"):
        cand = pd.to_datetime(s, format=fmt, errors="coerce")
        if cand.notna().mean() > 0.999:
            t = cand
            break
    if t is None:
        t = pd.to_datetime(s, dayfirst=True, format="mixed", errors="coerce")
    bad = int(t.isna().sum())
    if bad > 0.001 * len(t):
        sys.exit(f"[stage1] {bad} timestamps failed to parse, e.g. {s[t.isna()].head(3).tolist()}")

    hours = set(t.dt.hour.dropna().astype(int).unique())
    if not any(h >= 13 for h in hours) and any(1 <= h <= 7 for h in hours):
        pm = t.dt.hour.between(1, 7)
        t = t.where(~pm, t + pd.Timedelta(hours=12))
        print("         12-hour clock without AM/PM detected -> hours 1-7 shifted to PM")

    days = set(t.dt.day.dropna().astype(int).unique())
    months = set(t.dt.month.dropna().astype(int).unique())
    if not days <= _CAPTURE_DAYS or months != {7}:
        sys.exit(f"[stage1] timestamps outside 3-7 July 2017: days={sorted(days)} months={sorted(months)}")
    return t


# ---------------------------------------------------------------- hashing / splits
def _splitmix64(x):
    x = x.astype(np.uint64)
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def assign_split(group_id, seed):
    """0=train, 1=val, 2=test. Deterministic per (group, seed); a group never straddles."""
    u = (_splitmix64(group_id ^ np.uint64(seed * 0x5851F42D4C957F2D % (1 << 63))) >> np.uint64(11))
    u = u.astype(np.float64) / float(1 << 53)
    tr, va = C.SPLIT_FRACS
    return np.where(u < tr, 0, np.where(u < tr + va, 1, 2)).astype(np.int8)


# ---------------------------------------------------------------- raw files
def _extract_all(zip_path, dest):
    """Extract a zip (and any zips nested inside it) into dest."""
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    for inner in glob.glob(os.path.join(dest, "**", "*.zip"), recursive=True):
        sub = os.path.splitext(inner)[0]
        with zipfile.ZipFile(inner) as z:
            z.extractall(sub)
        os.remove(inner)


def find_csvs():
    """CSV paths to load. Uses extracted CSVs if present, otherwise unzips first."""
    csvs = sorted(glob.glob(os.path.join(C.RAW_DIR, "**", "*.csv"), recursive=True))
    if csvs:
        return csvs
    done = sorted(glob.glob(os.path.join(C.EXTRACT_DIR, "**", "*.csv"), recursive=True))
    if done:
        print(f"[stage1] using previously extracted CSVs in {C.EXTRACT_DIR}")
        return done
    zips = sorted(glob.glob(os.path.join(C.RAW_DIR, "**", "*.zip"), recursive=True))
    if not zips:
        sys.exit(f"[stage1] no CSVs or zips under {C.RAW_DIR}. Attach the dataset or set NSIDS_RAW.")
    os.makedirs(C.EXTRACT_DIR, exist_ok=True)
    for z in zips:
        print(f"[stage1] extracting {os.path.basename(z)} -> {C.EXTRACT_DIR}")
        _extract_all(z, os.path.join(C.EXTRACT_DIR, os.path.splitext(os.path.basename(z))[0]))
    csvs = sorted(glob.glob(os.path.join(C.EXTRACT_DIR, "**", "*.csv"), recursive=True))
    if not csvs:
        sys.exit("[stage1] zips extracted but contained no CSVs.")
    return csvs


# ---------------------------------------------------------------- main
def load_one(path):
    head = pd.read_csv(path, nrows=0, encoding_errors="replace")
    head.columns = head.columns.str.strip()
    meta, drop = _split_columns(head.columns)

    df = pd.read_csv(path, low_memory=False, encoding_errors="replace")
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.drop(columns=[c for c in drop if c in df.columns])

    out = pd.DataFrame({
        "src_ip": df[meta["src_ip"]].astype(str).str.strip(),
        "dst_ip": df[meta["dst_ip"]].astype(str).str.strip(),
        "src_port": pd.to_numeric(df[meta["src_port"]], errors="coerce").fillna(-1).astype(np.int32),
        "dst_port": pd.to_numeric(df[meta["dst_port"]], errors="coerce").fillna(-1).astype(np.int32),
        "proto": pd.to_numeric(df[meta["proto"]], errors="coerce").fillna(-1).astype(np.int16),
        "ts": parse_timestamps(df[meta["ts"]]).to_numpy(),
        "label_raw": df[meta["label"]].astype(str),
    })
    meta_cols = {meta[k] for k in ("src_ip", "dst_ip", "src_port", "ts", "label")}
    feat_cols = [c for c in df.columns if c not in meta_cols]
    feats = df[feat_cols].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    feats.columns = [c.strip() for c in feats.columns]
    return pd.concat([out.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)


def main():
    t0 = time.time()
    os.makedirs(C.STAGE1_DIR, exist_ok=True)
    print(f"[stage1] RAW_DIR = {C.RAW_DIR}")
    files = find_csvs()
    print(f"[stage1] {len(files)} CSV files | ATTEMPTED={C.ATTEMPTED}")

    head = pd.read_csv(files[0], nrows=0, encoding_errors="replace")
    _, dropped_cols = _split_columns(head.columns.str.strip())
    print(f"[stage1] non-feature columns dropped: {dropped_cols}")

    parts, per_file = [], {}
    for f in files:
        d = load_one(f)
        per_file[os.path.basename(f)] = int(len(d))
        print(f"         {os.path.basename(f):<40s} {len(d):>10,d} rows")
        parts.append(d)
    df = pd.concat(parts, ignore_index=True, join="outer")
    del parts

    meta_names = ["src_ip", "dst_ip", "src_port", "dst_port", "proto", "ts", "label_raw"]
    feat_all = [c for c in df.columns if c not in meta_names]
    df[feat_all] = df[feat_all].astype(np.float32)

    # ---- drop rows with NaN/inf features (the only deletion)
    arr = df[feat_all].to_numpy()
    ok = np.isfinite(arr).all(axis=1)
    n_bad = int((~ok).sum())
    df = df.loc[ok].reset_index(drop=True)
    del arr
    print(f"[stage1] dropped {n_bad:,} rows with NaN/inf features")

    # ---- labels
    df["label"], df["family"], df["attempted"] = _canon(df.pop("label_raw"))
    missing_cat = sorted(set(df["family"]) - set(C.CATEGORY_OF))
    if missing_cat:
        sys.exit(f"[stage1] families without a category in config.CATEGORY_OF: {missing_cat}")
    df["category"] = df["family"].map(C.CATEGORY_OF)

    # ---- model feature list
    const = [c for c in feat_all if df[c].nunique(dropna=False) <= 1]
    port_like = {"dstport", "destinationport", "srcport", "sourceport"}
    features = [c for c in feat_all if c not in const
                and not (C.DROP_PORT_FEATURES and _norm(c) in port_like)]
    dropped_features = sorted(set(feat_all) - set(features))
    print(f"[stage1] {len(features)} model features ({len(dropped_features)} dropped: constant/port)")

    # ---- eligibility: attempted policy, duplicates, conflicts
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    modelled = ~(df["attempted"].to_numpy() & (C.ATTEMPTED == "exclude"))
    fhash = pd.util.hash_pandas_object(df[features], index=False).to_numpy()
    df["feat_hash"] = fhash

    sub = df.loc[modelled, ["feat_hash", "family"]]
    fam_per_hash = sub.groupby("feat_hash")["family"].nunique()
    conflict_hashes = fam_per_hash.index[fam_per_hash > 1]
    conflict = df["feat_hash"].isin(conflict_hashes).to_numpy() & modelled
    dup = np.zeros(len(df), dtype=bool)
    dup[modelled] = sub.duplicated(subset=["feat_hash", "family"], keep="first").to_numpy()
    df["dup"] = dup
    df["conflict"] = conflict
    df["eligible"] = modelled & ~dup & ~conflict
    print(f"[stage1] duplicates={int(dup.sum()):,}  conflicts={int(conflict.sum()):,}  "
          f"eligible={int(df['eligible'].sum()):,}/{len(df):,}")

    # ---- grouped splits (5-tuple)
    gid = pd.util.hash_pandas_object(df[["src_ip", "src_port", "dst_ip", "dst_port", "proto"]],
                                     index=False).to_numpy().astype(np.uint64)
    df["group_id"] = gid
    # host-grouped benign: all benign flows of one source host land in the same split
    hid = pd.util.hash_pandas_object(df[["src_ip"]], index=False).to_numpy().astype(np.uint64)
    is_ben = (df["family"].to_numpy() == "BENIGN")
    gid_hb = np.where(is_ben, hid, gid)
    leak, leak_hb, hbb_share = {}, {}, {}
    host_counts = pd.Series(hid[is_ben]).value_counts()
    targets = np.array([C.SPLIT_FRACS[0], C.SPLIT_FRACS[1], 1 - sum(C.SPLIT_FRACS)]) * host_counts.sum()
    for s in C.SEEDS:
        # F2: size-balanced host assignment (shuffle hosts, greedy largest remaining deficit)
        order = np.random.default_rng(s + 777).permutation(len(host_counts))
        assigned = np.zeros(3)
        host_split = {}
        for j in order:
            h, n = host_counts.index[j], host_counts.iloc[j]
            k = int(np.argmax(targets - assigned))
            host_split[h] = k
            assigned[k] += n
        hb_split = pd.Series(hid).map(host_split).fillna(-1).astype(np.int8).to_numpy()
        df[f"split_hbb_s{s}"] = np.where(is_ben, hb_split, assign_split(gid, s)).astype(np.int8)
        hbb_share[s] = round(float(assigned[2] / assigned.sum()), 4)
        col = f"split_s{s}"
        df[col] = assign_split(gid, s)
        tr = (df[col] == 0).to_numpy()
        te = (df[col] == 2).to_numpy()
        leak[s] = float(np.isin(gid[te], gid[tr]).mean()) if te.any() else 0.0
        col_hb = f"split_hb_s{s}"
        df[col_hb] = assign_split(gid_hb, s)
        bte = is_ben & (df[col_hb] == 2).to_numpy()
        bfit = is_ben & (df[col_hb] != 2).to_numpy()
        leak_hb[s] = float(np.isin(hid[bte], hid[bfit]).mean()) if bte.any() else 0.0

    # ---- LOFO families
    el = df[df["eligible"]]
    fam_counts = el["family"].value_counts()
    cat_counts = el["category"].value_counts()
    lofo = sorted([f for f, n in fam_counts.items() if f != "BENIGN" and n >= C.MIN_FAMILY_N])
    rare = sorted([f for f, n in fam_counts.items() if f != "BENIGN" and n < C.MIN_FAMILY_N])
    lofo_cat = sorted([f for f, n in cat_counts.items() if f != "BENIGN" and n >= C.MIN_FAMILY_N])

    # ---- save
    df["label"] = df["label"].astype("category")
    df["family"] = df["family"].astype("category")
    df["category"] = df["category"].astype("category")
    df.to_parquet(C.FLOWS_PARQUET, index=False)
    with open(C.FEATURES_JSON, "w") as fh:
        json.dump({"features": features, "dropped": dropped_features}, fh, indent=2)

    ts_range = (df.groupby("family", observed=True)["ts"].agg(["min", "max"])
                .astype(str).to_dict(orient="index"))
    report = {
        "raw_dir": C.RAW_DIR, "attempted_policy": C.ATTEMPTED, "files": per_file,
        "rows_total": int(len(df)), "rows_dropped_nan_inf": n_bad,
        "attempted_flows": int(df["attempted"].sum()),
        "duplicates": int(dup.sum()), "conflicts": int(conflict.sum()),
        "eligible": int(df["eligible"].sum()),
        "n_features": len(features), "features_dropped": dropped_features,
        "labels_all": {str(k): int(v) for k, v in df["label"].value_counts().items()},
        "families_eligible": {str(k): int(v) for k, v in fam_counts.items()},
        "lofo_families": lofo, "rare_families_train_only": rare,
        "categories_eligible": {str(k): int(v) for k, v in cat_counts.items()},
        "lofo_categories": lofo_cat,
        "raw_label_to_family": {str(k): str(v) for k, v in
                                df[["label", "family"]].drop_duplicates().itertuples(index=False)},
        "family_time_range": ts_range,
        "test_groups_seen_in_train": {str(k): v for k, v in leak.items()},
        "hostbenign_test_hosts_seen_in_train_or_val": {str(k): v for k, v in leak_hb.items()},
        "hostbalanced_test_benign_share": {str(k): v for k, v in hbb_share.items()},
        "benign_source_hosts": int(df.loc[is_ben & df["eligible"].to_numpy(), "src_ip"].nunique()),
        "split_sizes_seed42": {str(k): int(v) for k, v in
                               df.loc[df["eligible"], "split_s42"].value_counts().sort_index().items()},
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(C.STAGE1_REPORT, "w") as fh:
        json.dump(report, fh, indent=2)

    print("\n================ STAGE 1 SUMMARY ================")
    print(f"rows kept          : {len(df):,}")
    print(f"attempted flows    : {report['attempted_flows']:,}  (policy: {C.ATTEMPTED})")
    print(f"eligible rows      : {report['eligible']:,}")
    print(f"model features     : {len(features)}")
    print("eligible per family:")
    for k, v in fam_counts.items():
        tag = "  <- held out in LOFO" if k in lofo else ("  (train only, too small)" if k in rare else "")
        print(f"   {k:<18s} {v:>10,d}{tag}")
    print("eligible per category (category-level LOFO = real zero-day test):")
    for k, v in cat_counts.items():
        tag = "  <- held out" if k in lofo_cat else ("" if k == "BENIGN" else "  (train only)")
        print(f"   {k:<18s} {v:>10,d}{tag}")
    print("family time ranges (check against the published schedule):")
    for k, v in ts_range.items():
        print(f"   {k:<18s} {v['min']}  ->  {v['max']}")
    print(f"test 5-tuples also in train (must be 0): {leak}")
    print(f"host-benign split: test benign hosts also in train/val (must be 0): {leak_hb}")
    print(f"eligible benign source hosts: {report['benign_source_hosts']:,}")
    print(f"host-balanced split: test share of benign flows per seed (target 0.15): {hbb_share}")
    print(f"saved -> {C.FLOWS_PARQUET}")
    print(f"done in {report['runtime_s']}s")


if __name__ == "__main__":
    main()
