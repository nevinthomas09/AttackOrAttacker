"""
transfer2018.py - does the 2017 system work on a DIFFERENT network? (CSE-CIC-IDS2018)

Run:  python -m v2.transfer2018 prepare                 # once: 2018 CSVs -> parquet + windows
      python -m v2.transfer2018 evaluate --seeds 42     # needs the 2017 Stage 1 + Stage 2 outputs

Data: the corrected CSE-CIC-IDS2018 (Liu, Engelen et al., IEEE CNS 2022), produced with the
same fixed CICFlowMeter as the corrected 2017 data, so the feature columns match.
Set NSIDS_RAW_2018 to the folder holding its CSVs.

PROTOCOL (fixed before any 2018 result was seen)
  * Nothing is tuned on 2018. Features, rules, model settings: exactly as for 2017.
  * Scenario A  cross-network:          train on ALL 2017 attacks, test on 2018.
  * Scenario B  cross-network zero-day: train on 2017 WITHOUT category C, test on 2018's C.
  * Calibration: thresholds, conformal fusion and rule grounding use only the 2018 BENIGN
    calibration half (what a real deployment has: its own normal traffic). Every metric is
    measured on the other, untouched 2018 benign half + 2018 attacks.
    "frozen_*" columns carry 2017 thresholds over unchanged, to expose calibration drift.
  * Beacon2 re-test on 2018 uses the SAME three conditions as on 2017:
      (a) Bot recall@1% of rules_v2 exceeds rules_v1c (at achieved FPR <= 1.2%);
      (b) Beacon2 is not the dominant source of rules_v2's benign false alarms
          (strict reading also reported: no larger than any other rule's share);
      (c) adding rules_v2 to the fused detector lowers no category's recall by more than
          config.DROP_TOLERANCE in scenario B (the zero-day analogue of 2017's leave-one-out).
  * Extra outputs: per-incident recall (source host x label), rule predicate evidence and
    window-feature medians per 2018 category (to explain category-level collapses).

MEMORY: window features need a host's FULL traffic, so they are computed on every flow,
one capture day (file) at a time so peak memory is one day, not the whole dataset.
Consequence: the 24 h service-popularity feature (Beacon2 only) has no history from the
previous day, so early-day services look rarer -> Beacon2 fires MORE on benign (a harder
test, never an inflated one). All other window features use <= 10 min windows.
Model features are kept for every attack flow plus a seeded random sample of benign flows
(NSIDS_2018_BENIGN_RATE, default 0.05), then capped with seeded random sampling at 3M benign
and 300k per attack family (random sampling leaves recall unbiased; counts before the caps are
in prepare_report.json). Attempted flows are excluded, as in 2017.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from v2 import config as C
from v2 import lofo
from v2.stage1_prepare import _canon, _norm, _split_columns, _splitmix64

RAW_2018 = os.environ.get("NSIDS_RAW_2018", "")
T_DIR = os.path.join(C.WORK_DIR, "transfer2018")
FLOWS18 = os.path.join(T_DIR, "flows2018.parquet")
WIN18 = os.path.join(T_DIR, "windows2018.parquet")
BEACON18 = os.path.join(T_DIR, "beacon2018.parquet")
REPORT18 = os.path.join(T_DIR, "prepare_report.json")
BENIGN_RATE = float(os.environ.get("NSIDS_2018_BENIGN_RATE", "0.05"))
BENIGN_CAP = 3_000_000
ATTACK_CAP_PER_FAMILY = 300_000     # random, seeded: keeps recall unbiased, bounds memory
CHUNK = 1_000_000
DEDICATED_BENIGN_SHARE = 0.05


# ====================================================================== prepare
def parse_ts_2018(raw):
    s = pd.Series(raw).astype(str).str.strip()
    t = None
    for fmt in ("ISO8601", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %I:%M:%S %p", "%Y-%m-%d %H:%M:%S"):
        cand = pd.to_datetime(s, format=fmt, errors="coerce")
        if cand.notna().mean() > 0.999:
            t = cand
            break
    if t is None:
        t = pd.to_datetime(s, dayfirst=True, format="mixed", errors="coerce")
    bad = t.isna()
    if bad.mean() > 0.001:
        sys.exit(f"[2018] {int(bad.sum())} timestamps failed to parse, e.g. {s[bad].head(3).tolist()}")
    years, months = set(t.dt.year.dropna().astype(int)), set(t.dt.month.dropna().astype(int))
    if years != {2018} or not months <= {2, 3}:
        sys.exit(f"[2018] timestamps outside Feb-Mar 2018: years={sorted(years)} months={sorted(months)}")
    return t.fillna(t.min())


def _hash_str(values):
    return pd.util.hash_array(np.asarray(values, dtype=object).astype(str)).astype(np.int64)


def _mem():
    try:
        import psutil
        return f"RAM used {psutil.virtual_memory().used / 1e9:.1f} GB"
    except Exception:
        return ""


def prepare():
    from v2.stage2_windows import _col, compute_window_features
    from v2.stage2b_beacon import compute_beacon_features
    t0 = time.time()
    if not RAW_2018 or not os.path.isdir(RAW_2018):
        sys.exit("[2018] set NSIDS_RAW_2018 to the folder with the corrected CSE-CIC-IDS2018 CSVs")
    files = sorted(glob.glob(os.path.join(RAW_2018, "**", "*.csv"), recursive=True))
    if not files:
        sys.exit(f"[2018] no CSVs under {RAW_2018}")
    os.makedirs(T_DIR, exist_ok=True)
    with open(C.FEATURES_JSON) as fh:
        feats17 = json.load(fh)["features"]          # the frozen 2017 feature list
    print(f"[2018] {len(files)} CSV files | benign sample rate {BENIGN_RATE} | 2017 features: {len(feats17)}")
    print("[2018] windows are computed PER CAPTURE DAY (one file at a time) to bound memory")

    kept_parts, win_parts, bea_parts, per_file, offset = [], [], [], {}, 0
    prof = pd.DataFrame(columns=["benign", "total"], dtype=np.int64)
    label_counts = {}
    for fi, path in enumerate(files):
        head = pd.read_csv(path, nrows=0, encoding_errors="replace")
        head.columns = head.columns.str.strip()
        meta, drop = _split_columns(head.columns)
        norm_cols = {_norm(c): c for c in head.columns}
        missing = [f for f in feats17 if _norm(f) not in norm_cols]
        if missing:
            sys.exit(f"[2018] {os.path.basename(path)} lacks 2017 feature columns: {missing}")
        fmap = {f: norm_cols[_norm(f)] for f in feats17}
        c_bwd = _col(head, "Total Length of Bwd Packet", "Total Length of Bwd Packets", "TotLen Bwd Pkts")
        c_fwd = _col(head, "Total Length of Fwd Packet", "Total Length of Fwd Packets", "TotLen Fwd Pkts")
        c_rf, c_rb = _col(head, "Fwd RST Flags"), _col(head, "Bwd RST Flags")
        W = {k: [] for k in ("src", "dst", "dport", "t", "fail", "rst", "lbytes")}
        file_kept, n_file = [], 0
        for ci, ch in enumerate(pd.read_csv(path, chunksize=CHUNK, low_memory=False, encoding_errors="replace")):
            ch.columns = ch.columns.str.strip()
            ch = ch.loc[:, ~ch.columns.duplicated()]
            n = len(ch)
            label, family, attempted = _canon(ch[meta["label"]].astype(str))
            unknown = sorted(set(family) - set(C.CATEGORY_OF))
            if unknown:
                sys.exit(f"[2018] families without a category: {unknown}")
            ts = parse_ts_2018(ch[meta["ts"]])
            src = ch[meta["src_ip"]].astype(str).str.strip().to_numpy()
            dst = ch[meta["dst_ip"]].astype(str).str.strip().to_numpy()
            dport = pd.to_numeric(ch[meta["dst_port"]], errors="coerce").fillna(-1).astype(np.int32).to_numpy()
            num = lambda c: pd.to_numeric(ch[c], errors="coerce").fillna(0).to_numpy(np.float32)
            src_h, dst_h = _hash_str(src), _hash_str(dst)
            W["src"].append(src_h); W["dst"].append(dst_h); W["dport"].append(dport)
            W["t"].append(ts.astype("int64").to_numpy() / 1e9)
            W["fail"].append((num(c_bwd) <= 0).astype(np.float32))
            W["rst"].append(((num(c_rf) > 0) | (num(c_rb) > 0)).astype(np.float32))
            W["lbytes"].append(np.log1p(np.maximum(num(c_fwd), 0)).astype(np.float32))

            is_ben = family == "BENIGN"
            g = pd.DataFrame({"src": src_h, "benign": is_ben.astype(np.int64), "total": 1}).groupby("src").sum()
            prof = prof.add(g, fill_value=0)
            for k, v in pd.Series(label).value_counts().items():
                label_counts[k] = label_counts.get(k, 0) + int(v)

            rng = np.random.default_rng(1000 * fi + ci + 2018)
            keep = (~is_ben & ~attempted) | (is_ben & (rng.random(n) < BENIGN_RATE))
            idx = np.flatnonzero(keep)
            part = pd.DataFrame({f: pd.to_numeric(ch[fmap[f]].iloc[idx], errors="coerce").astype(np.float32).values
                                 for f in feats17})
            part["src_ip"], part["dst_ip"] = src[idx], dst[idx]
            part["src_port"] = pd.to_numeric(ch[meta["src_port"]].iloc[idx], errors="coerce").fillna(-1).astype(np.int32).values
            part["dst_port"] = dport[idx]
            part["proto"] = pd.to_numeric(ch[meta["proto"]].iloc[idx], errors="coerce").fillna(-1).astype(np.int16).values
            part["ts"] = ts.iloc[idx].values
            part["label"], part["family"] = label[idx], family[idx]
            part["row_in_file"] = n_file + idx
            file_kept.append(part)
            n_file += n
            del ch

        # ---- this day's windows (causal, label-free), then keep only the sampled rows
        arr = {k: np.concatenate(v) for k, v in W.items()}
        del W
        wdf = pd.DataFrame({"src_ip": arr["src"], "dst_ip": arr["dst"], "dst_port": arr["dport"]})
        t = arr["t"].astype(np.float64)
        win = compute_window_features(wdf, t, arr["fail"].astype(np.float64), arr["rst"].astype(np.float64),
                                      arr["lbytes"].astype(np.float64), verbose=False)
        bea = compute_beacon_features(wdf, t, arr["lbytes"].astype(np.float64))
        del wdf, arr, t
        fk = pd.concat(file_kept, ignore_index=True)
        del file_kept
        rows = fk["row_in_file"].to_numpy()
        win_parts.append(win.iloc[rows].reset_index(drop=True))
        bea_parts.append(bea.iloc[rows].reset_index(drop=True))
        del win, bea
        fk = fk.drop(columns=["row_in_file"])
        kept_parts.append(fk)
        per_file[os.path.basename(path)] = n_file
        offset += n_file
        print(f"   {os.path.basename(path):<45s} {n_file:>11,d} flows | kept {len(fk):,} | "
              f"{time.time() - t0:.0f}s | {_mem()}")

    kept = pd.concat(kept_parts, ignore_index=True)
    win = pd.concat(win_parts, ignore_index=True)
    bea = pd.concat(bea_parts, ignore_index=True)
    del kept_parts, win_parts, bea_parts
    fam_all = kept["family"].to_numpy()
    before_cap = {str(k): int(v) for k, v in pd.Series(fam_all).value_counts().items()}
    keep_mask = np.ones(len(kept), bool)
    rng_cap = np.random.default_rng(2018)
    for f in np.unique(fam_all):
        idx = np.flatnonzero(fam_all == f)
        cap = BENIGN_CAP if f == "BENIGN" else ATTACK_CAP_PER_FAMILY
        if len(idx) > cap:
            keep_mask[np.sort(rng_cap.choice(idx, len(idx) - cap, replace=False))] = False
    if not keep_mask.all():
        kept = kept[keep_mask].reset_index(drop=True)
        win = win[keep_mask].reset_index(drop=True)
        bea = bea[keep_mask].reset_index(drop=True)

    # ---- same cleaning rules as 2017
    X = kept[feats17].to_numpy()
    finite = np.isfinite(X).all(axis=1)
    del X
    kept["category"] = kept["family"].map(C.CATEGORY_OF)
    fh = pd.util.hash_pandas_object(kept[feats17].fillna(0), index=False).to_numpy()
    sub = pd.DataFrame({"h": fh, "family": kept["family"].to_numpy()})
    conflict = sub["h"].isin(sub.groupby("h")["family"].nunique().pipe(lambda s: s.index[s > 1])).to_numpy()
    dup = sub.duplicated(["h", "family"], keep="first").to_numpy()
    kept["eligible"] = finite & ~conflict & ~dup
    gid = pd.util.hash_pandas_object(kept[["src_ip", "src_port", "dst_ip", "dst_port", "proto"]],
                                     index=False).to_numpy().astype(np.uint64)
    u = (_splitmix64(gid ^ np.uint64(2018)) >> np.uint64(11)).astype(np.float64) / float(1 << 53)
    kept["benign_half"] = np.where(u < 0.5, "calib", "test")       # only meaningful for benign rows
    prof["benign_share"] = prof["benign"] / prof["total"]
    share = prof["benign_share"].reindex(_hash_str(kept["src_ip"].to_numpy())).to_numpy()
    kept["source_type"] = np.where(share < DEDICATED_BENIGN_SHARE, "dedicated", "mixed")

    for c in ("label", "family", "category", "source_type", "benign_half", "src_ip", "dst_ip"):
        kept[c] = kept[c].astype("category")
    kept.to_parquet(FLOWS18, index=False)
    win.to_parquet(WIN18, index=False)
    bea.to_parquet(BEACON18, index=False)
    el = kept[kept["eligible"]]
    rep = {"files": per_file, "flows_total": int(offset), "kept": int(len(kept)), "eligible": int(len(el)),
           "labels_all_flows": label_counts, "kept_before_caps": before_cap,
           "caps": {"benign": BENIGN_CAP, "attack_per_family": ATTACK_CAP_PER_FAMILY},
           "categories_eligible": {str(k): int(v) for k, v in el["category"].value_counts().items()},
           "source_type_by_category": {f"{a}|{b}": int(v) for (a, b), v in
                                       el.groupby(["category", "source_type"], observed=True).size().items()},
           "time_range": [str(kept["ts"].min()), str(kept["ts"].max())],
           "windows": "computed per capture day (file); 24h service popularity has no cross-day history",
           "runtime_s": round(time.time() - t0)}
    with open(REPORT18, "w") as fh_:
        json.dump(rep, fh_, indent=2)
    print(json.dumps({k: rep[k] for k in ("flows_total", "kept", "eligible", "labels_all_flows",
                                          "categories_eligible", "source_type_by_category", "time_range")},
                     indent=2))
    print(f"[2018] prepared in {rep['runtime_s']}s -> {T_DIR} | {_mem()}")


# ====================================================================== evaluate
def _ae_score(model, X, med, scale, device, transform, batch=500_000):
    """Mean reconstruction error, scored in chunks (never holds all per-feature errors)."""
    import torch
    out = np.empty(len(X), np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), batch):
            z = torch.from_numpy(transform(X[i:i + batch], med, scale)).to(device)
            out[i:i + batch] = ((model(z) - z) ** 2).mean(dim=1).cpu().numpy()
    return out


def _metrics(s_cal, s_ben, s_ho, frozen_thr=None):
    thr = lofo.thresholds_from_benign(s_cal)
    row = lofo.fold_metrics(s_ben, s_ho, None, thr)
    t1 = f"{C.PRIMARY_FPR * 100:g}%"
    if frozen_thr is not None:
        row[f"frozen_recall@{t1}"] = float((np.asarray(s_ho) > frozen_thr).mean())
        row[f"frozen_fpr@{t1}"] = float((np.asarray(s_ben) > frozen_thr).mean())
    else:
        row[f"frozen_recall@{t1}"] = np.nan
        row[f"frozen_fpr@{t1}"] = np.nan
    return row, thr[C.PRIMARY_FPR]


def evaluate(seeds, scenarios):
    from v2.baseline_gbm import build_matrix, train
    from v2.stage3_autoencoder import fit_scaler, train_ae, transform
    from v2.stage4_rules import RULE_SETS, CALIBRATED, benign_percentile, rank_score_with_random_ties, rule_truths
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df17, _ = lofo.load_flows()
    X17f, nf, _ = build_matrix(df17, ["flow"], C.DEFAULT_DROP)
    X17w, nw, _ = build_matrix(df17, ["flow", "window"], C.DEFAULT_DROP)
    y17 = (df17["family"].astype(str).to_numpy() != "BENIGN").astype(np.int8)
    cat17 = df17["category"].astype(str).to_numpy()
    el17 = df17["eligible"].to_numpy()

    df18 = pd.read_parquet(FLOWS18)
    win18 = pd.read_parquet(WIN18)
    bea18 = pd.read_parquet(BEACON18)
    X18f = df18[nf].to_numpy(np.float32)
    X18w = np.hstack([X18f, win18[[c for c in nw if c not in nf]].to_numpy(np.float32)])
    assert X18w.shape[1] == X17w.shape[1]
    fam18 = df18["family"].astype(str).to_numpy()
    cat18 = df18["category"].astype(str).to_numpy()
    el18 = df18["eligible"].to_numpy()
    half = df18["benign_half"].astype(str).to_numpy()
    stype = df18["source_type"].astype(str).to_numpy()
    cal = np.flatnonzero(el18 & (fam18 == "BENIGN") & (half == "calib"))
    ben = np.flatnonzero(el18 & (fam18 == "BENIGN") & (half == "test"))
    cats = [c for c in lofo.heldout_units("category")
            if (el18 & (cat18 == c)).sum() >= C.MIN_FAMILY_N]
    print(f"[2018] device={device} | benign calib {len(cal):,} / test {len(ben):,} | categories tested: {cats}")
    feats_rules = pd.concat([win18, bea18], axis=1)
    src18 = df18["src_ip"].astype(str).to_numpy()
    lab18 = df18["label"].astype(str).to_numpy()
    host_type = pd.Series(stype, index=src18).groupby(level=0).first()
    stype_of_host = lambda hosts: hosts.map(host_type).to_numpy()

    # window-feature medians per 2018 category (seed-independent; explains collapses)
    show = ["src_n_60", "src_uports_60", "src_portratio_60", "src_fail_60", "pair_n_600",
            "pair_iat_cv_600", "dst_usrc_60", "src_uhosts_600"]
    med_rows = []
    for c in cats + ["BENIGN"]:
        m = ben if c == "BENIGN" else np.flatnonzero(el18 & (cat18 == c))
        med_rows.append({"category": c, "flows": int(len(m)), **win18[show].iloc[m].median().round(3).to_dict()})
    pd.DataFrame(med_rows).to_csv(os.path.join(C.RESULTS_DIR, "transfer2018_window_medians.csv"), index=False)

    rows, inc_rows, pred_rows, fp_rows = [], [], [], []
    for seed in seeds:
        sp = df17[f"split_s{seed}"].to_numpy()
        va_ben17 = np.flatnonzero(el17 & (y17 == 0) & (sp == 1))

        # ---- label-free channels (identical in both scenarios)
        tr_b = np.flatnonzero(el17 & (y17 == 0) & (sp == 0))
        tr_b = np.sort(np.random.default_rng(seed).choice(tr_b, min(1_000_000, len(tr_b)), replace=False))
        med, scale = fit_scaler(X17w[tr_b])
        ae = train_ae(transform(X17w[tr_b], med, scale), transform(X17w[va_ben17], med, scale),
                      seed, device, 15, 16)
        ae18 = _ae_score(ae, X18w, med, scale, device, transform)
        ae17v = _ae_score(ae, X17w[va_ben17], med, scale, device, transform)
        ae_frozen = lofo.thresholds_from_benign(ae17v)[C.PRIMARY_FPR]

        rule_scores, rule_top = {}, {}
        for v in ("v1c", "v2"):
            Tdf, preds = rule_truths(RULE_SETS[v], feats_rules, cal)    # grounded on 2018 benign calib
            T = Tdf.to_numpy()
            if v in CALIBRATED:
                T = np.stack([benign_percentile(np.sort(T[cal, j]), T[:, j]) for j in range(T.shape[1])], axis=1)
            rule_scores[f"rules_{v}"] = rank_score_with_random_ties(T.max(axis=1), seed)
            rule_top[f"rules_{v}"] = np.array(list(RULE_SETS[v]))[T.argmax(axis=1)]
            if seed == seeds[0]:
                for rule, vals in preds.items():
                    for c in cats + ["BENIGN"]:
                        m = ben if c == "BENIGN" else np.flatnonzero(el18 & (cat18 == c))
                        d = {"rule_set": v, "rule": rule, "category": c, "flows": int(len(m))}
                        for pr, val in zip(RULE_SETS[v][rule], vals):
                            d[f"{pr[0]}:{pr[1]}"] = round(float((val[m] > 0.99).mean()), 4)
                        pred_rows.append(d)
            # which rule causes the benign false alarms at the 1% threshold
            s_r = rule_scores[f"rules_{v}"]
            t1r = lofo.thresholds_from_benign(s_r[cal])[C.PRIMARY_FPR]
            fp = ben[s_r[ben] > t1r]
            sh = pd.Series(rule_top[f"rules_{v}"][fp]).value_counts(normalize=True)
            for rule in RULE_SETS[v]:
                fp_rows.append({"rule_set": v, "seed": seed, "rule": rule, "fp_share": float(sh.get(rule, 0.0)),
                                "benign_fpr": float(len(fp) / len(ben))})

        for scen in scenarios:
            plan = [("A", None)] if scen == "A" else [("B", c) for c in cats]
            for scen_name, held in plan:
                keep17 = el17 & ((cat17 != held) if held else True)
                tr, va = np.flatnonzero(keep17 & (sp == 0)), np.flatnonzero(keep17 & (sp == 1))
                sc = {}
                frozen = {}
                for nm, X17, X18, bal in (("gbm_flow_bal", X17f, X18f, True), ("gbm_flow+window", X17w, X18w, False)):
                    clf = train(X17, y17, cat17, tr, va, seed, bal)
                    sc[nm] = clf.predict_proba(X18)[:, 1]
                    frozen[nm] = lofo.thresholds_from_benign(clf.predict_proba(X17[va_ben17])[:, 1])[C.PRIMARY_FPR]
                sc["ae_flow+window"] = ae18
                frozen["ae_flow+window"] = ae_frozen
                sc.update(rule_scores)

                # conformal fusion of the three learned channels, calibrated on 2018 benign only
                perm = np.random.default_rng(12345).permutation(len(cal))
                c_half, t_half = cal[perm[: len(cal) // 2]], cal[perm[len(cal) // 2:]]
                chans = ["gbm_flow_bal", "gbm_flow+window", "ae_flow+window"]
                pmin = None
                for ch in chans:
                    p = lofo.conformal_pvalues(sc[ch], sc[ch][c_half])
                    pmin = p if pmin is None else np.minimum(pmin, p)
                sc["fuse_all"] = -np.log10(np.minimum(1.0, len(chans) * pmin))
                p4 = np.minimum(pmin, lofo.conformal_pvalues(sc["rules_v2"], sc["rules_v2"][c_half]))
                sc["fuse4_v2"] = -np.log10(np.minimum(1.0, 4 * p4))
                p4c = np.minimum(pmin, lofo.conformal_pvalues(sc["rules_v1c"], sc["rules_v1c"][c_half]))
                sc["fuse4_v1c"] = -np.log10(np.minimum(1.0, 4 * p4c))   # Tier 3 F1: rule set fixed in advance

                test_cats = [held] if held else cats
                for system, s in sc.items():
                    s_cal = s[t_half] if system.startswith("fuse") else s[cal]
                    for c in test_cats:
                        ho = np.flatnonzero(el18 & (cat18 == c))
                        r, t1 = _metrics(s_cal, s[ben], s[ho], frozen.get(system))
                        mixed = stype[ho] == "mixed"
                        inc = pd.DataFrame({"host": src18[ho], "label": lab18[ho], "hit": s[ho] > t1})
                        inc = inc.groupby(["host", "label"]).agg(flows=("hit", "size"), hits=("hit", "sum")).reset_index()
                        inc["recall"] = inc["hits"] / inc["flows"]
                        inc["source_type"] = stype_of_host(inc["host"])
                        inc.insert(0, "seed", seed); inc.insert(0, "category", c)
                        inc.insert(0, "system", system); inc.insert(0, "scenario", scen_name)
                        inc_rows.append(inc)
                        r.update({"scenario": scen_name, "system": system, "category": c, "seed": seed,
                                  "n": int(len(ho)), "n_mixed": int(mixed.sum()),
                                  "recall@1%_mixed": float((s[ho][mixed] > t1).mean()) if mixed.any() else np.nan,
                                  "recall@1%_dedicated": float((s[ho][~mixed] > t1).mean()) if (~mixed).any() else np.nan})
                        rows.append(r)
                print(f"[2018] seed {seed} scenario {scen_name}" + (f" (2017 without {held})" if held else "") + " done")

    out = pd.DataFrame(rows)
    front = ["scenario", "system", "category", "seed", "n", "recall@0.1%", "recall@1%", "recall@5%", "fpr@1%",
             "frozen_recall@1%", "frozen_fpr@1%", "n_mixed", "recall@1%_mixed", "recall@1%_dedicated", "pr_auc"]
    out = out[front + [c for c in out.columns if c not in front]]
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    out.to_csv(os.path.join(C.RESULTS_DIR, "transfer2018.csv"), index=False)

    pd.set_option("display.width", 250)
    for scen in sorted(out["scenario"].unique()):
        piv = out[out["scenario"] == scen].pivot_table(index="system", columns="category", values="recall@1%",
                                                        aggfunc="mean")
        piv["macro"] = piv.mean(axis=1)
        print(f"\n[2018] scenario {scen}: recall@1% (2018-calibrated), mean over seeds")
        print(piv.round(3).to_string())
    print("\n[2018] calibration drift: 2017 thresholds carried over unchanged (fpr should be ~0.01)")
    print(out.dropna(subset=["frozen_fpr@1%"]).groupby(["scenario", "system"])[["fpr@1%", "frozen_fpr@1%"]]
          .mean().round(4).to_string())
    inc = pd.concat(inc_rows, ignore_index=True)
    inc.to_csv(os.path.join(C.RESULTS_DIR, "transfer2018_incidents.csv"), index=False)
    pd.DataFrame(pred_rows).to_csv(os.path.join(C.RESULTS_DIR, "transfer2018_rule_predicates.csv"), index=False)
    fpd = pd.DataFrame(fp_rows)
    fpd.to_csv(os.path.join(C.RESULTS_DIR, "transfer2018_rule_fp_sources.csv"), index=False)

    print("\n[2018] independent events: incidents (source host x label) per category")
    print(inc.drop_duplicates(["category", "host", "label"]).groupby("category")
          .agg(incidents=("label", "size"), hosts=("host", "nunique")).to_string())
    ib = inc[inc["scenario"] == "B"].groupby(["system", "category", "host", "label"])["recall"].mean().reset_index()
    ib = ib.groupby(["system", "category"])["recall"].mean().unstack()
    ib["incident_macro"] = ib.mean(axis=1)
    print("\n[2018] scenario B, INCIDENT-level recall@1% (each incident weighs 1; mean over seeds)")
    print(ib.round(3).to_string())
    print("\n[2018] window-feature medians per category (2018):")
    print(pd.DataFrame(med_rows).to_string(index=False))
    pv = pd.DataFrame(pred_rows)
    print("\n[2018] rules v1c predicate evidence (share of flows with truth > 0.99), Scan rule:")
    print(pv[(pv.rule_set == "v1c") & (pv.rule == "Scan")].dropna(axis=1, how="all").to_string(index=False))

    # ---- Beacon2: the SAME three conditions as on 2017
    A = out[out["scenario"] == "A"]
    Bs = out[out["scenario"] == "B"]
    bot = lambda sysn: A[(A.system == sysn) & (A.category == "Bot")]["recall@1%"].mean()
    v1c_bot, v2_bot = bot("rules_v1c"), bot("rules_v2")
    v2_fpr = A[A.system == "rules_v2"]["fpr@1%"].mean()
    cond_a = (v2_bot > v1c_bot) and (v2_fpr <= 0.012)
    sh = fpd[fpd.rule_set == "v2"].groupby("rule")["fp_share"].mean()
    others = sh.drop("Beacon2")
    cond_b = sh["Beacon2"] < others.max()
    cond_b_strict = sh["Beacon2"] <= others.min()
    drops = {}
    for c in cats:
        f3 = Bs[(Bs.system == "fuse_all") & (Bs.category == c)]["recall@1%"].mean()
        f4 = Bs[(Bs.system == "fuse4_v2") & (Bs.category == c)]["recall@1%"].mean()
        drops[c] = round(float(f3 - f4), 4)
    cond_c = all(d <= C.DROP_TOLERANCE for d in drops.values())
    print("\n[2018] Beacon2 re-test with the SAME three conditions as 2017:")
    print(f"   (a) Bot recall rules_v2 {v2_bot:.3f} vs rules_v1c {v1c_bot:.3f}, v2 FPR {v2_fpr:.4f} -> "
          f"{'met' if cond_a else 'NOT met'}")
    print(f"   (b) share of rules_v2 benign false alarms by rule: {sh.round(3).to_dict()}")
    print(f"       Beacon2 not the dominant source -> {'met' if cond_b else 'NOT met'} "
          f"| strict (<= every other rule) -> {'met' if cond_b_strict else 'NOT met'}")
    print(f"   (c) scenario B recall drop when rules_v2 joins the fused detector: {drops} "
          f"(tolerance {C.DROP_TOLERANCE}) -> {'met' if cond_c else 'NOT met'}")
    print(f"[2018] Beacon2 full verdict: {'VALIDATED' if (cond_a and cond_b and cond_c) else 'NOT validated'}")
    print(f"\nsaved -> {os.path.join(C.RESULTS_DIR, 'transfer2018.csv')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "evaluate"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[42])
    ap.add_argument("--scenarios", nargs="*", default=["A", "B"], choices=["A", "B"])
    args = ap.parse_args()
    if args.step == "prepare":
        prepare()
    else:
        evaluate(args.seeds, args.scenarios)


if __name__ == "__main__":
    main()
