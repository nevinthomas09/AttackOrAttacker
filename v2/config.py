"""
config.py - paths and experiment settings for the v2 pipeline.

Every path can be overridden with an environment variable, so the same code runs
on Kaggle, Colab or a laptop without edits:

    NSIDS_RAW        folder containing the corrected CIC-IDS2017 CSVs (searched recursively)
    NSIDS_WORK       folder where every stage writes its outputs
    NSIDS_ATTEMPTED  'exclude' (default) or 'merge' for Engelen's "X - Attempted" flows
"""
import glob
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_ON_KAGGLE = os.path.isdir("/kaggle/working")


def _default_raw_dir():
    """/kaggle/input if anything is attached there; NSIDS_RAW overrides.

    Attach ONLY the CIC-IDS2017 corrected dataset to the notebook, because every CSV
    or zip under this folder is picked up (searched recursively).
    """
    env = os.environ.get("NSIDS_RAW")
    if env:
        return env
    base = "/kaggle/input"
    if os.path.isdir(base) and (glob.glob(os.path.join(base, "**", "*.csv"), recursive=True)
                                or glob.glob(os.path.join(base, "**", "*.zip"), recursive=True)):
        return base
    return os.path.join(_REPO, "data", "raw")


# ---------------------------------------------------------------- paths
RAW_DIR = _default_raw_dir()
WORK_DIR = os.environ.get(
    "NSIDS_WORK", "/kaggle/working/nsids" if _ON_KAGGLE else os.path.join(_REPO, "work"))

EXTRACT_DIR = os.path.join(WORK_DIR, "raw_extracted")   # zips are unpacked here (input is read-only)
STAGE1_DIR = os.path.join(WORK_DIR, "stage1")
FLOWS_PARQUET = os.path.join(STAGE1_DIR, "flows.parquet")
FEATURES_JSON = os.path.join(STAGE1_DIR, "features.json")
STAGE1_REPORT = os.path.join(STAGE1_DIR, "stage1_report.json")
RESULTS_DIR = os.path.join(WORK_DIR, "results")

# ---------------------------------------------------------------- data policy
# Engelen's "X - Attempted" flows transmitted no payload.
#   exclude: drop them from training and evaluation (clean, harsher test)  <- default
#   merge:   fold them into their attack class (comparable to original labels)
# They are kept in the flow table either way, because they are real traffic that
# later window features must see.
ATTEMPTED = os.environ.get("NSIDS_ATTEMPTED", "exclude").lower()
assert ATTEMPTED in ("exclude", "merge"), ATTEMPTED

# Ports identify the service, not the behaviour; they are a known CIC-IDS2017
# shortcut (Engelen et al.). Kept as metadata, excluded from model features.
DROP_PORT_FEATURES = True

# ---------------------------------------------------------------- protocol
SEEDS = [42, 7, 13, 101, 2024]
SPLIT_FRACS = (0.70, 0.15)        # train, val; remainder is test.
# Split grouping (lofo --split):
#   "tuple"       every flow grouped by 5-tuple (default)
#   "hostbenign"  BENIGN flows grouped by SOURCE HOST, so validation and test benign come from
#                 different machines; attack flows still grouped by 5-tuple. Sensitivity check
#                 for whether a 1% FPR threshold holds on hosts it was never calibrated on.
SPLIT_MODES = ("tuple", "hostbenign", "hostbalanced")
#   "hostbalanced" (Tier 3, F2): benign hosts shuffled with the seed and assigned greedily to the split with the
#                 largest remaining deficit against 70/15/15 of benign flows; attacks still grouped by 5-tuple.
# A fusion "drop" when adding a channel = any category's recall falling by more than this.
# Fixed before the Tier-1 runs and applied to 2017 and 2018 alike.
DROP_TOLERANCE = 0.005
MIN_FAMILY_N = 100                # families below this are trained on but never held out
FPR_TARGETS = [0.001, 0.01, 0.05]
PRIMARY_FPR = 0.01                # headline metric: recall @ 1% FPR (threshold from val benign)
TRAIN_BENIGN_CAP = 500_000        # benign rows used for supervised training (speed)
# LightGBM is only reproducible when its threads do not exceed the CPU cores. Kaggle sessions
# have 4 cores, so this stays 4 there (identical to all earlier runs); smaller machines use fewer.
N_THREADS = max(1, min(4, os.cpu_count() or 1))

# Behaviour categories. Category-level LOFO holds out a whole behaviour (the real
# zero-day test); family-level LOFO holds out one variant while its siblings train.
CATEGORY_OF = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS", "DDoS": "DoS",
    "FTP-Patator": "BruteForce", "SSH-Patator": "BruteForce",
    "Web": "Web",
    "Bot": "Bot",
    "PortScan": "Scan",
    "Infiltration": "Infiltration",
    "Heartbleed": "Heartbleed",
}

# Feature groups that can be dropped for shortcut tests (--drop <group>).
# 'fingerprint': TCP-stack values that identify the sending machine/OS rather than
# the behaviour. Every CIC-IDS2017 attack comes from the same attacker infrastructure.
FEATURE_GROUPS = {
    "fingerprint": ["FWD Init Win Bytes", "Bwd Init Win Bytes", "Fwd Seg Size Min"],
}
# Locked after Stage 1b: dropping these cut held-out Bot recall@1% from 0.96 to 0.48
# and Scan from 0.26 to 0.08, i.e. they partly identify the attacker machine.
# Every model drops them by default; pass --drop none to reproduce the shortcut.
DEFAULT_DROP = ["fingerprint"]
