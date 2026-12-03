"""
tier2_hindy.py - H3: reproduce Hindy et al. (Electronics 2020) and measure protocol inflation.

Run:
  python -m v2.tier2_hindy reproduce --data /path/to/zero-day-detection/DataFiles/CIC   # Steps A + A2
  python -m v2.tier2_hindy ourprotocol --seeds 42 7 13 101 2024 [--host-disjoint]       # Step B

Faithful to the authors' public code (github.com/AbertayMachineLearningGroup/zero-day-detection):
  * features: every column except the index column and ip_src/ip_dst (ports and protocol stay in,
    as in their code); correlation filter 0.9 fitted on Monday benign; StandardScaler on Monday benign;
  * split: 75/25 random row split of Monday benign, random_state=1 (sklearn train_test_split);
  * model: Dense 15 -> 9 -> 15 (no activation = linear, kernel init U(-0.05, 0.05), L2 1e-4 added to
    the loss as 1e-4 * sum(W^2) per hidden kernel), linear output layer (Glorot uniform), MSE loss,
    Adadelta (lr 1.0, rho 0.95, eps 1e-7, Keras 2 defaults), batch 1024, 50 epochs;
  * evaluation: per file, share of flows whose per-flow MSE is above each threshold in
    {0.05, 0.10, ..., 0.95}; for benign, the share BELOW (specificity), on the 25% validation part.
Step A2: same, but one threshold = 99th percentile of validation-benign MSE (1% FPR).
Step B : same architecture, preprocessing and training on OUR 101 features and protocol.
The decision rule for H3 is in DECISIONS_TIER2.md and was fixed before this was run.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from torch import nn

from v2 import config as C

THRESHOLDS = [round(0.05 * k, 2) for k in range(1, 20)]
PUBLISHED = {"n_features": 18,
             "benign": {0.15: 95.19, 0.10: 90.47, 0.05: 81.13},
             "attacks": {"GoldenEye": 90.01, "Hulk": 98.43, "PortScan": 98.47, "DDoS": 99.67}}
OUT_DIR = os.path.join(C.RESULTS_DIR, "tier2")


# ------------------------------------------------------------------ model (their architecture)
class HindyAE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.hidden = nn.ModuleList([nn.Linear(d, 15), nn.Linear(15, 9), nn.Linear(9, 15)])
        for layer in self.hidden:                       # Keras 'uniform' = U(-0.05, 0.05), zero bias
            nn.init.uniform_(layer.weight, -0.05, 0.05)
            nn.init.zeros_(layer.bias)
        self.out = nn.Linear(15, d)                      # Keras default: Glorot uniform, zero bias
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        for layer in self.hidden:                        # no activation: linear, as in their code
            x = layer(x)
        return self.out(x)

    def l2(self):
        return sum((layer.weight ** 2).sum() for layer in self.hidden)


def train_hindy(Xtr, seed, device, epochs=50, batch=1024, l2=1e-4, verbose=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HindyAE(Xtr.shape[1]).to(device)
    opt = torch.optim.Adadelta(model.parameters(), lr=1.0, rho=0.95, eps=1e-7)
    X = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32)).to(device)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(len(X), generator=g).to(device)
        tot = 0.0
        for i in range(0, len(X), batch):
            xb = X[perm[i:i + batch]]
            loss = ((model(xb) - xb) ** 2).mean() + l2 * model.l2()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"      epoch {ep + 1:>2} loss {tot / len(X):.5f}")
    return model


@torch.no_grad()
def mse(model, X, device, batch=262144):
    out = np.empty(len(X), np.float64)
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch], dtype=np.float32)).to(device)
        out[i:i + batch] = ((model(xb) - xb) ** 2).mean(dim=1).cpu().numpy()
    return out


def drop_correlated(df, threshold=0.9):
    """Their helper.dataframe_drop_correlated_columns, verbatim logic."""
    corr = df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > threshold)]
    return df.drop(columns=to_drop), to_drop


# ------------------------------------------------------------------ Steps A and A2
def read_their_csv(path):
    df = pd.read_csv(path).dropna()
    df = df.drop(columns=["ip_src", "ip_dst"])
    return df.drop(columns=df.columns[0])                # their code drops the first (index) column


def reproduce(data_dir, seeds):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    device = "cuda" if torch.cuda.is_available() else "cpu"
    normal_path = os.path.join(data_dir, "biflow_Monday-WorkingHours_Fixed.csv")
    normal = read_their_csv(normal_path)
    normal, to_drop = drop_correlated(normal, 0.9)
    n_feat = normal.shape[1]
    scaler = StandardScaler().fit(normal.values)
    Z = scaler.transform(normal.values)
    tr, va = train_test_split(Z, test_size=0.25, random_state=1)
    attack_files = sorted(f for f in glob.glob(os.path.join(data_dir, "*.csv")) if f != normal_path)
    print(f"[hindy A] features after correlation filter: {n_feat} (published 18) | dropped {len(to_drop)}")
    print(f"[hindy A] benign train {len(tr):,} / validation {len(va):,} | attack files {len(attack_files)}")
    attacks = {}
    for f in attack_files:
        a = read_their_csv(f).drop(columns=to_drop)
        name = re.sub(r"^new_biflow_\w+?-WorkingHours_", "", os.path.basename(f)).replace(".csv", "")
        attacks[name] = scaler.transform(a.values)

    rows = []
    for seed in seeds:
        model = train_hindy(tr, seed, device, verbose=True)
        e_va = mse(model, va, device)
        thr_1pct = float(np.quantile(e_va, 0.99, method="higher"))
        base = {"seed": seed, "n_features": n_feat}
        for th in THRESHOLDS:
            rows.append({**base, "step": "A", "file": "BENIGN (specificity)", "threshold": th,
                         "value": 100 * float((e_va < th).mean())})
        rows.append({**base, "step": "A2", "file": "BENIGN (specificity)", "threshold": thr_1pct,
                     "value": 100 * float((e_va <= thr_1pct).mean())})
        for name, X in attacks.items():
            e = mse(model, X, device)
            for th in THRESHOLDS:
                rows.append({**base, "step": "A", "file": name, "threshold": th,
                             "value": 100 * float((e > th).mean())})
            rows.append({**base, "step": "A2", "file": name, "threshold": thr_1pct,
                         "value": 100 * float((e > thr_1pct).mean())})
        print(f"[hindy A] seed {seed} done | 1%-FPR threshold = {thr_1pct:.4f}")
    res = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    res.to_csv(os.path.join(OUT_DIR, "hindy_reproduction.csv"), index=False)

    # ---- the reproduction check fixed in advance
    A = res[res.step == "A"].groupby(["file", "threshold"])["value"].mean()
    checks = []
    for th, pub in PUBLISHED["benign"].items():
        ours = A.loc[("BENIGN (specificity)", th)]
        checks.append((f"benign specificity @ {th}", pub, ours))
    for key, pub in PUBLISHED["attacks"].items():
        fname = [f for f in attacks if f.lower() == key.lower()]
        if not fname:
            checks.append((f"{key} (file not found)", pub, np.nan))
            continue
        ours = max(A.loc[(fname[0], th)] for th in (0.05, 0.10, 0.15))
        checks.append((f"{key} best of 0.05/0.10/0.15", pub, ours))
    chk = pd.DataFrame(checks, columns=["published value", "paper", "ours (mean of seeds)"])
    chk["abs diff"] = (chk["paper"] - chk["ours (mean of seeds)"]).abs()
    chk["within 5 pts"] = chk["abs diff"] <= 5
    n_ok = int(chk["within 5 pts"].sum())
    verdict = "SUCCEEDS" if (n_feat == PUBLISHED["n_features"] and n_ok >= 6) else "FAILS"
    chk.to_csv(os.path.join(OUT_DIR, "hindy_reproduction_check.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n[hindy A] reproduction check fixed in advance (DECISIONS_TIER2.md, H3):")
    print(chk.round(2).to_string(index=False))
    print(f"[hindy A] features {n_feat} vs 18; {n_ok}/7 values within 5 points -> REPRODUCTION {verdict}")

    # ---- A vs A2 per class: what the published thresholds cost in false positives
    spec = res[(res.step == "A") & (res.file == "BENIGN (specificity)")].groupby("threshold")["value"].mean()
    tab = []
    for name in ["BENIGN (specificity)"] + sorted(attacks):
        r = {"file": name}
        for th in (0.15, 0.10, 0.05):
            r[f"A @ {th} (FPR {100 - spec.loc[th]:.1f}%)"] = A.loc[(name, th)]
        r["A2 @ 1% FPR"] = res[(res.step == "A2") & (res.file == name)]["value"].mean()
        tab.append(r)
    tab = pd.DataFrame(tab)
    tab.to_csv(os.path.join(OUT_DIR, "hindy_A_vs_A2.csv"), index=False)
    print("\n[hindy A/A2] detection (%) at the published thresholds vs at 1% FPR (mean of seeds):")
    print(tab.round(2).to_string(index=False))


# ------------------------------------------------------------------ Step B (our protocol)
def ourprotocol(seeds, host_disjoint, level="category"):
    from sklearn.preprocessing import StandardScaler
    from v2 import lofo
    from v2.baseline_gbm import build_matrix
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df, _ = lofo.load_flows()
    X, names, _ = build_matrix(df, ["flow", "window"], C.DEFAULT_DROP)
    fam = df["family"].astype(str).to_numpy()
    el = df["eligible"].to_numpy()
    name = "hindy_ae_" + level + lofo.variant_suffix("tuple", host_disjoint)
    units = lofo.heldout_units(level)
    rows = []
    print(f"[hindy B] {name}: {len(names)} features before their correlation filter | device {device}")
    for seed in seeds:
        sp = df[f"split_s{seed}"].to_numpy()
        cache = None
        for unit in units:
            ix = lofo.fold_indices(df, unit, seed, level, "tuple", host_disjoint)
            if cache is None or host_disjoint:
                ben_tr = ix["train"][fam[ix["train"]] == "BENIGN"]
                if len(ben_tr) > 1_000_000:
                    ben_tr = np.sort(np.random.default_rng(seed).choice(ben_tr, 1_000_000, replace=False))
                tr_df = pd.DataFrame(X[ben_tr], columns=names)
                kept, to_drop = drop_correlated(tr_df, 0.9)
                cols = [names.index(c) for c in kept.columns]
                scaler = StandardScaler().fit(kept.values)
                model = train_hindy(scaler.transform(kept.values), seed, device)
                need = np.flatnonzero(el & ((sp != 0) | (fam != "BENIGN")))
                score = np.full(len(df), np.nan)
                Zs = scaler.transform(X[need][:, cols])
                score[need] = mse(model, np.nan_to_num(Zs, posinf=1e6, neginf=-1e6), device)
                cache = True
                if seed == seeds[0] and unit == units[0]:
                    print(f"[hindy B] features after correlation filter: {len(cols)}")
            s_val, s_ben = score[ix["val_benign"]], score[ix["test_benign"]]
            s_ho, s_kn = score[ix["test_heldout"]], score[ix["test_known_attack"]]
            row = lofo.evaluate_fold(name, unit, seed, s_val, s_ben, s_ho, s_kn, level)
            lofo.save_fold_scores(lofo.score_path(name, unit, seed), ix, s_val, s_ben, s_ho, s_kn,
                                  lofo.thresholds_from_benign(s_val))
            rows.append(row)
            print(f"seed {seed:>4} | held out {unit:<11s} recall@1% {row['recall@1%']:.3f} | "
                  f"fpr@1% {row['fpr@1%']:.4f}")
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(C.RESULTS_DIR, f"{name}.csv"), index=False)
    lofo.print_summary(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["reproduce", "ourprotocol"])
    ap.add_argument("--data", default="")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--host-disjoint", action="store_true")
    args = ap.parse_args()
    if args.step == "reproduce":
        if not os.path.isdir(args.data):
            raise SystemExit("--data must point to zero-day-detection/DataFiles/CIC")
        reproduce(args.data, args.seeds or [42, 7, 13])
    else:
        ourprotocol(args.seeds or C.SEEDS, args.host_disjoint)


if __name__ == "__main__":
    main()
