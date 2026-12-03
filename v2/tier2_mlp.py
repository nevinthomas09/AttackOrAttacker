"""
tier2_mlp.py - H1 / H2: does logic integrated into training help unseen-category detection?

Run:  python -m v2.tier2_mlp --mode ref         [--host-disjoint] [--seeds ...]
      python -m v2.tier2_mlp --mode ltn_labels  [--host-disjoint]     # H2: Bizzarri et al. axioms
      python -m v2.tier2_mlp --mode ltn_rules   [--host-disjoint]     # H1: rule-derived axioms
      python -m v2.tier2_mlp --mode augment     [--host-disjoint]     # H7: same points, BCE instead of logic
      add --no-benign-rule-points to ltn_rules / augment                 # Tier 4, H9 (DECISIONS_TIER4.md)
Needs: Stage 1/2/2b outputs and stage4 rules v1c truths (rules_v1c_final_s<seed>.parquet).

All three modes share ONE model and ONE training loop; only the loss differs.
  model : MLP 101 -> 128 -> 64 -> 1 (ReLU), output p(x) = P(attack | x)
  input : signed log1p, robust scaling (fit on training benign), clip +-10
  CE    : binary cross-entropy with category-balanced weights (as GBM-flow), Adam 1e-3,
          batch 4096, <= 15 epochs, early stopping on validation CE (patience 3)
  LTN   : Real Logic with the pMeanError universal aggregator (p = 2) and product semantics,
          SatAgg over axioms = pMeanError (p = 2); loss = CE + 1.0 * (1 - SatAgg)   [fixed in advance]
  ltn_labels (H2): forall x in benign: not Attack(x);  forall x in attack: Attack(x)
                   (the benign / not-benign axioms of Bizzarri et al. 2024, binary form)
  ltn_rules  (H1): forall x in benign: not Attack(x);  and for each frozen v1c rule R:
                   forall x in S_R: Attack(x), where S_R = training points with calibrated rule truth
                   >= 0.99 plus 5,000 synthetic points: random training-benign flows whose window
                   features in R's predicates are moved to R's extreme region (high -> benign 99.9th
                   percentile or above, low -> 0.1th percentile or below, gates satisfied).
  augment    (H7): no logic. The same rule-region points S_R, sampled identically (1024 per rule per batch),
                   enter as cross-entropy examples labelled Attack: loss = CE + 1.0 * mean_R BCE(S_R, 1).
The held-out category never enters training; host-disjoint removes its hosts as in Tier 1.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from v2 import config as C
from v2 import lofo
from v2.baseline_gbm import build_matrix, sample_weights
from v2.stage3_autoencoder import fit_scaler, transform

MODES = ("ref", "ltn_labels", "ltn_rules", "augment")
P_AGG = 2
AXIOM_WEIGHT = 1.0
N_SYNTH_PER_RULE = 5000
BATCH = 4096
MAX_EPOCHS = 15
PATIENCE = 3
TRAIN_BENIGN_CAP = 500_000


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def forall(truth, p=P_AGG):
    """LTN pMeanError universal quantifier: 1 - (mean((1 - a)^p))^(1/p)."""
    return 1.0 - torch.mean((1.0 - truth).clamp(min=0) ** p).clamp(min=1e-12) ** (1.0 / p)


def sat_agg(sats, p=P_AGG):
    return forall(torch.stack(sats), p)


def synthetic_rule_points(Xs, names, ben_idx, rules, ref_vals, rng):
    """Benign flows moved into each rule's extreme region (in RAW feature space)."""
    out = {}
    for rule, preds in rules.items():
        base = Xs[rng.choice(ben_idx, N_SYNTH_PER_RULE, replace=True)].copy()
        for pr in preds:
            kind, feat = pr[0], pr[1]
            j = names.index(feat)
            v = ref_vals[feat]
            if kind == "high":
                lo = np.quantile(v, 0.999)
                hi = max(lo * 3, lo + 1.0)
                base[:, j] = rng.uniform(lo, hi, len(base))
            elif kind in ("low", "low_valid"):
                vv = v[v >= 0] if kind == "low_valid" else v
                base[:, j] = rng.uniform(vv.min(), np.quantile(vv, 0.001) + 1e-12, len(base))
            elif kind == "gate_ge":
                base[:, j] = np.maximum(base[:, j], pr[2])
        out[rule] = base.astype(np.float32)
    return out


def train_mode(mode, Z, y, cat, tr, va, seed, device, rule_sets=None):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    w_tr = torch.tensor(sample_weights(tr, y, cat, True), dtype=torch.float32, device=device)
    w_va = torch.tensor(sample_weights(va, y, cat, True), dtype=torch.float32, device=device)
    Xtr = torch.from_numpy(Z[tr]).to(device)
    ytr = torch.from_numpy(y[tr].astype(np.float32)).to(device)
    Xva = torch.from_numpy(Z[va]).to(device)
    yva = torch.from_numpy(y[va].astype(np.float32)).to(device)
    model = MLP(Z.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad = np.inf, None, 0
    rule_tensors = {r: torch.from_numpy(v).to(device) for r, v in (rule_sets or {}).items()}
    for ep in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g).to(device)
        for i in range(0, len(Xtr), BATCH):
            b = perm[i:i + BATCH]
            logit = model(Xtr[b])
            loss = (bce(logit, ytr[b]) * w_tr[b]).sum() / w_tr[b].sum()
            if mode == "augment":                                          # H7: same points, plain BCE
                terms = []
                for r, T in rule_tensors.items():
                    j = torch.randint(0, len(T), (min(1024, len(T)),), generator=g).to(device)
                    lt = model(T[j])
                    terms.append(bce(lt, torch.ones_like(lt)).mean())
                loss = loss + AXIOM_WEIGHT * torch.stack(terms).mean()
            if mode in ("ltn_labels", "ltn_rules"):
                p = torch.sigmoid(logit)
                ben, atk = ytr[b] == 0, ytr[b] == 1
                sats = []
                if ben.any():
                    sats.append(forall(1.0 - p[ben]))                      # forall benign: not Attack
                if mode == "ltn_labels" and atk.any():
                    sats.append(forall(p[atk]))                             # forall attack: Attack
                if mode == "ltn_rules":
                    for r, T in rule_tensors.items():                       # forall x in S_R: Attack
                        j = torch.randint(0, len(T), (min(1024, len(T)),), generator=g).to(device)
                        sats.append(forall(torch.sigmoid(model(T[j]))))
                if sats:
                    loss = loss + AXIOM_WEIGHT * (1.0 - sat_agg(sats))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = sum(((bce(model(Xva[i:i + 65536]), yva[i:i + 65536]) * w_va[i:i + 65536]).sum()).item()
                     for i in range(0, len(Xva), 65536)) / w_va.sum().item()
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, ep + 1


@torch.no_grad()
def predict(model, Z, idx, device):
    out = np.empty(len(idx), np.float32)
    for i in range(0, len(idx), 262144):
        out[i:i + 262144] = torch.sigmoid(model(torch.from_numpy(Z[idx[i:i + 262144]]).to(device))).cpu().numpy()
    return out


def main():
    global AXIOM_WEIGHT
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--level", choices=["category", "family"], default="category")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--host-disjoint", action="store_true")
    ap.add_argument("--axiom-weight", type=float, default=AXIOM_WEIGHT,
                    help="sensitivity check only (default 1.0 = the setting fixed in advance)")
    ap.add_argument("--no-benign-rule-points", action="store_true",
                    help="Tier 4 (H9): drop BENIGN training flows from the real rule-region points S_R; "
                         "attack flows and the synthetic points stay. Random draws are unchanged.")
    args = ap.parse_args()
    if args.no_benign_rule_points and args.mode not in ("ltn_rules", "augment"):
        raise SystemExit("--no-benign-rule-points needs --mode ltn_rules or augment")
    seeds = args.seeds or C.SEEDS
    AXIOM_WEIGHT = args.axiom_weight
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df, _ = lofo.load_flows()
    X, names, _ = build_matrix(df, ["flow", "window"], C.DEFAULT_DROP)
    y = (df["family"].astype(str).to_numpy() != "BENIGN").astype(np.int8)
    cat = df["category"].astype(str).to_numpy()
    fam = df["family"].astype(str).to_numpy()
    units = lofo.heldout_units(args.level)
    name = f"mlp_{args.mode.replace('_', '')}_{args.level}" + lofo.variant_suffix("tuple", args.host_disjoint) \
        + (f"_w{args.axiom_weight:g}" if args.axiom_weight != 1.0 else "") \
        + ("_nb" if args.no_benign_rule_points else "")
    print(f"[tier2] {name} | device {device} | {len(names)} features | seeds {seeds}")
    rules = None
    if args.mode in ("ltn_rules", "augment"):
        from v2.stage4_rules import RULE_SETS, STAGE4_DIR
        rules = RULE_SETS["v1c"]

    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        R = None
        if rules is not None:
            path = os.path.join(STAGE4_DIR, f"rules_v1c_final_s{seed}.parquet")
            if not os.path.exists(path):
                raise SystemExit(f"missing {path}: run stage4_rules --version v1c --seeds {seed} first")
            R = pd.read_parquet(path)[list(rules)].to_numpy()
        for unit in units:
            t0 = time.time()
            ix = lofo.fold_indices(df, unit, seed, args.level, "tuple", args.host_disjoint)
            tr, va = ix["train"], ix["val"]
            ben_tr = tr[y[tr] == 0]
            if len(ben_tr) > TRAIN_BENIGN_CAP:
                keep_b = np.sort(rng.choice(ben_tr, TRAIN_BENIGN_CAP, replace=False))
                tr = np.sort(np.r_[keep_b, tr[y[tr] == 1]])
                ben_tr = keep_b
            med, scale = fit_scaler(X[ben_tr])
            Z = transform(X, med, scale)
            rule_sets = None
            sr_counts = {"sr_real_benign": 0, "sr_real_attack": 0, "sr_synth": 0}
            if R is not None:
                ref_vals = {pr[1]: X[ben_tr, names.index(pr[1])] for pl in rules.values() for pr in pl}
                synth = synthetic_rule_points(X, names, ben_tr, rules, ref_vals, rng)
                rule_sets = {}
                for j, r in enumerate(rules):
                    real = tr[R[tr, j] >= 0.99]
                    if args.no_benign_rule_points:                          # Tier 4, H9
                        real = real[y[real] == 1]
                    sr_counts["sr_real_benign"] += int((y[real] == 0).sum())
                    sr_counts["sr_real_attack"] += int((y[real] == 1).sum())
                    sr_counts["sr_synth"] += len(synth[r])
                    pts = np.vstack([Z[real], transform(synth[r], med, scale)]) if len(real) else \
                        transform(synth[r], med, scale)
                    rule_sets[r] = pts.astype(np.float32)
            model, n_ep = train_mode(args.mode, Z, y, cat, tr, va, seed, device, rule_sets)
            s_val = predict(model, Z, ix["val_benign"], device)
            s_ben = predict(model, Z, ix["test_benign"], device)
            s_ho = predict(model, Z, ix["test_heldout"], device)
            s_kn = predict(model, Z, ix["test_known_attack"], device)
            row = lofo.evaluate_fold(name, unit, seed, s_val, s_ben, s_ho, s_kn, args.level)
            lofo.save_fold_scores(lofo.score_path(name, unit, seed), ix, s_val, s_ben, s_ho, s_kn,
                                  lofo.thresholds_from_benign(s_val))
            row["epochs"] = n_ep
            row.update(sr_counts)       # rule-region points summed over the five rules (0 for ref / ltn_labels)
            row["secs"] = round(time.time() - t0, 1)
            rows.append(row)
            print(f"seed {seed:>4} | held out {unit:<11s} recall@1% {row['recall@1%']:.3f} | "
                  f"fpr@1% {row['fpr@1%']:.4f} | epochs {n_ep} | {row['secs']}s")
            del Z
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(C.RESULTS_DIR, f"{name}.csv"), index=False)
    lofo.print_summary(rows)


if __name__ == "__main__":
    main()
