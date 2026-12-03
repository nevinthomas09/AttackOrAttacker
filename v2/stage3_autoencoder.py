"""
stage3_autoencoder.py - benign-only autoencoder: the novelty channel.

Run:  python -m v2.stage3_autoencoder                         # flow + window, seed 42
      python -m v2.stage3_autoencoder --views flow            # flow only
      python -m v2.stage3_autoencoder --seeds 42 7 13
      python -m v2.stage3_autoencoder --host-disjoint     # retrained per held-out unit without its hosts
      python -m v2.stage3_autoencoder --split hostbenign  # val/test benign from different hosts

Idea: learn to reconstruct NORMAL traffic only. Anything the network cannot
rebuild well is unusual. It never sees an attack label, so it has no notion of
"what attackers look like" - it cannot learn the attacker-host shortcut.

Because it is trained on benign traffic alone, ONE model per seed serves every
held-out unit: the held-out category never influenced it. Evaluation still runs
through the same leave-one-out harness so numbers are directly comparable.

Preprocessing (fit on train benign only):
  signed log1p  ->  robust scale (median / IQR, falls back to std)  ->  clip to +-10
Score = mean squared reconstruction error across features (higher = more novel).

GPU is used automatically when available (Kaggle: Accelerator = GPU T4 or P100).
Outputs: results/<name>.csv, results/scores/<name>/*.npz, results/<name>_feature_error.csv
"""
import argparse
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # needed for deterministic cuBLAS
import numpy as np
import pandas as pd
import torch
from torch import nn

from v2 import config as C
from v2 import lofo
from v2.baseline_gbm import build_matrix

BATCH = 4096
MAX_TRAIN = 1_000_000


class AE(nn.Module):
    def __init__(self, d, latent=16):
        super().__init__()
        h1, h2 = max(64, d), max(32, d // 2)
        self.enc = nn.Sequential(nn.Linear(d, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(),
                                 nn.Linear(h2, latent))
        self.dec = nn.Sequential(nn.Linear(latent, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(),
                                 nn.Linear(h1, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def fit_scaler(X):
    Xt = np.sign(X) * np.log1p(np.abs(X))
    med = np.median(Xt, axis=0)
    q75, q25 = np.percentile(Xt, [75, 25], axis=0)
    scale = q75 - q25
    std = Xt.std(axis=0)
    scale = np.where(scale > 1e-6, scale, np.where(std > 1e-6, std, 1.0))
    return med.astype(np.float32), scale.astype(np.float32)


def transform(X, med, scale):
    Xt = np.sign(X) * np.log1p(np.abs(X))
    return np.clip((Xt - med) / scale, -10, 10).astype(np.float32)


@torch.no_grad()
def per_feature_error(model, Z, device):
    out = np.empty_like(Z)
    model.eval()
    for i in range(0, len(Z), 65536):
        xb = torch.from_numpy(Z[i:i + 65536]).to(device)
        out[i:i + 65536] = ((model(xb) - xb) ** 2).cpu().numpy()
    return out


def train_ae(Ztr, Zva, seed, device, epochs, latent, lr=1e-3, patience=3):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    model = AE(Ztr.shape[1], latent).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    Xtr = torch.from_numpy(Ztr).to(device)
    Xva = torch.from_numpy(Zva).to(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, bad = np.inf, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g).to(device)
        tot = 0.0
        for i in range(0, len(Xtr), BATCH):
            xb = Xtr[perm[i:i + BATCH]]
            loss = ((model(xb) - xb) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            vl = np.mean([((model(Xva[i:i + 65536]) - Xva[i:i + 65536]) ** 2).mean().item()
                          for i in range(0, len(Xva), 65536)])
        print(f"   epoch {ep:>2} | train mse {tot / len(Xtr):.5f} | val-benign mse {vl:.5f}")
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"   early stop (best val {best:.5f})")
                break
    model.load_state_dict(best_state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", nargs="+", choices=["flow", "window"], default=["flow", "window"])
    ap.add_argument("--level", choices=["category", "family"], default="category")
    ap.add_argument("--seeds", type=int, nargs="*", default=[42])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--latent", type=int, default=16)
    ap.add_argument("--split", choices=list(C.SPLIT_MODES), default="tuple")
    ap.add_argument("--host-disjoint", action="store_true",
                    help="retrain per held-out unit on benign traffic that excludes its source hosts")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[stage3] device = {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else
                                          "  -- no GPU found; this works but is slower"))
    df, _ = lofo.load_flows()
    X, features, removed = build_matrix(df, args.views, C.DEFAULT_DROP)
    name = "ae_" + "+".join(args.views) + "_" + args.level + lofo.variant_suffix(args.split, args.host_disjoint)
    print(f"[{name}] {len(features)} features (fingerprint removed: {removed})")

    fam = df["family"].astype(str).to_numpy()
    el = df["eligible"].to_numpy()
    units = lofo.heldout_units(args.level)
    rows, ferr_rows = [], []
    rng_cap = lambda seed, idx: (np.sort(np.random.default_rng(seed).choice(idx, MAX_TRAIN, replace=False))
                                 if len(idx) > MAX_TRAIN else idx)

    def fit_and_score(ben_tr, ben_va, seed, label):
        med, scale = fit_scaler(X[ben_tr])
        print(f"[{name}] seed {seed} {label}: training on {len(ben_tr):,} benign flows")
        model = train_ae(transform(X[ben_tr], med, scale), transform(X[ben_va], med, scale),
                         seed, device, args.epochs, args.latent)
        need = np.flatnonzero(el & (sp != 0) | (el & (fam != "BENIGN")))
        err = per_feature_error(model, transform(X[need], med, scale), device)
        score = np.full(len(df), np.nan, dtype=np.float32)
        score[need] = err.mean(axis=1)
        return score, err, need

    for seed in args.seeds:
        t0 = time.time()
        sp = df[lofo.split_column(seed, args.split)].to_numpy()
        shared = None
        if not args.host_disjoint:
            ben_tr = rng_cap(seed, np.flatnonzero(el & (fam == "BENIGN") & (sp == 0)))
            ben_va = np.flatnonzero(el & (fam == "BENIGN") & (sp == 1))
            shared = fit_and_score(ben_tr, ben_va, seed, "(all units)")
            score, err, need = shared
            print(f"[{name}] seed {seed}: trained + scored in {time.time() - t0:.0f}s")
            # which features the AE fails on, per category (explanations build on this)
            err_df = pd.DataFrame(err, columns=features)
            err_df["category"] = df["category"].astype(str).to_numpy()[need]
            top = err_df.groupby("category").mean()
            for c, r in top.iterrows():
                for rank, (f, v) in enumerate(r.sort_values(ascending=False).head(8).items(), 1):
                    ferr_rows.append({"seed": seed, "category": c, "rank": rank, "feature": f,
                                      "mean_sq_error": round(float(v), 4)})
            del err

        for unit in units:
            ix = lofo.fold_indices(df, unit, seed, args.level, args.split, args.host_disjoint)
            if args.host_disjoint:
                ben_tr = rng_cap(seed, ix["train"][fam[ix["train"]] == "BENIGN"])
                score, err, need = fit_and_score(ben_tr, ix["val_benign"], seed,
                                                 f"(without {len(ix['blocked_hosts'])} host(s) of {unit})")
                del err
            s_val, s_ben = score[ix["val_benign"]], score[ix["test_benign"]]
            s_ho, s_known = score[ix["test_heldout"]], score[ix["test_known_attack"]]
            row = lofo.evaluate_fold(name, unit, seed, s_val, s_ben, s_ho, s_known, args.level)
            lofo.save_fold_scores(lofo.score_path(name, unit, seed), ix, s_val, s_ben, s_ho, s_known,
                                  lofo.thresholds_from_benign(s_val))
            rows.append(row)
            print(f"seed {seed:>3} | held out {unit:<18s} n={row['n_heldout']:>7,d} | "
                  f"recall@0.1/1/5% {row['recall@0.1%']:.3f}/{row['recall@1%']:.3f}/{row['recall@5%']:.3f} | "
                  f"fpr@1% {row['fpr@1%']:.4f} | PR-AUC {row['pr_auc']:.3f} (chance {row['pr_chance']:.4f})")

    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(C.RESULTS_DIR, f"{name}.csv"), index=False)
    pd.DataFrame(ferr_rows).to_csv(os.path.join(C.RESULTS_DIR, f"{name}_feature_error.csv"), index=False)
    lofo.print_summary(rows)
    print(f"\nsaved -> {os.path.join(C.RESULTS_DIR, name + '.csv')}")


if __name__ == "__main__":
    main()
