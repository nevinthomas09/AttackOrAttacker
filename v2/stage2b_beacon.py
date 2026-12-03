"""
stage2b_beacon.py - two extra causal features for beacon detection (rules v2 only).

Run:  python -m v2.stage2b_beacon

Written AFTER rules v1 showed that "regular timing" alone is common in benign
traffic. The additions follow the standard beacon-detection recipe (timing
regularity + size regularity + destination rarity) rather than anything fitted
to this dataset. They are saved in a SEPARATE file so the learned channels
(GBM, autoencoder) keep exactly the features they were evaluated with.

  pair_lbytes_std_600   spread of log forward bytes across repeats of the same
                        (src, dst, dst_port) conversation in the last 10 min.
                        Low = every connection carries the same-sized payload.
                        -1 when the conversation has fewer than 3 flows (undefined).
  svc_usrc_24h          distinct source hosts that contacted this (dst, dst_port)
                        service in the last 24 h, up to and including this flow.
                        Low = a service almost nobody talks to.

Both are label-free and causal (only flows at or before t_i are used).
"""
import json
import os
import time

import numpy as np
import pandas as pd

from v2 import config as C
from v2.stage2_windows import STAGE2_DIR, _col, _std, rolling

BEACON_PARQUET = os.path.join(STAGE2_DIR, "beacon_features.parquet")
BEACON_JSON = os.path.join(STAGE2_DIR, "beacon_features.json")


def compute_beacon_features(df, t, lbytes):
    """df needs src_ip, dst_ip, dst_port (any hashable dtype). Shared by 2017 and 2018."""
    n, _, _, s, ss = rolling(t, ["src_ip", "dst_ip", "dst_port"], df, x=lbytes[:, None], W=600)
    pair_std = np.where(n >= 3, _std(s[:, 0], ss[:, 0], n), -1.0)
    _, usrc, _, _, _ = rolling(t, ["dst_ip", "dst_port"], df, a="src_ip", W=86400)
    out = pd.DataFrame({"pair_lbytes_std_600": pair_std, "svc_usrc_24h": usrc}).astype(np.float32)
    assert np.isfinite(out.to_numpy()).all()
    return out


def main():
    t0 = time.time()
    import pyarrow.parquet as pq
    head = pd.DataFrame(columns=pq.read_schema(C.FLOWS_PARQUET).names)
    c_fwd = _col(head, "Total Length of Fwd Packet", "Total Length of Fwd Packets", "TotLen Fwd Pkts")
    df = pd.read_parquet(C.FLOWS_PARQUET, columns=["src_ip", "dst_ip", "dst_port", "ts", c_fwd])
    t = (df["ts"].astype("int64").to_numpy() / 1e9).astype(np.float64)
    lbytes = np.log1p(np.maximum(df[c_fwd].to_numpy(dtype=np.float64), 0.0))

    out = compute_beacon_features(df, t, lbytes)
    out.to_parquet(BEACON_PARQUET, index=False)
    with open(BEACON_JSON, "w") as fh:
        json.dump({"features": list(out.columns)}, fh, indent=2)
    print(f"[stage2b] saved -> {BEACON_PARQUET} ({time.time() - t0:.0f}s)")


def load_beacon():
    return pd.read_parquet(BEACON_PARQUET)


if __name__ == "__main__":
    main()
