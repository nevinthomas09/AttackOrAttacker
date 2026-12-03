# Attack or Attacker

Code, decision rules and result files for *Attack or Attacker: A Leakage-Controlled Evaluation of Neural and
Neuro-Symbolic Detection of Unseen Network Attacks*.

The study holds out one attack category at a time on the corrected CIC-IDS2017 and CSE-CIC-IDS2018 datasets and
asks whether detectors find the unseen **attack** or merely recognise the **attacker's** machine. Every experiment
is evaluated at a fixed 1% false-positive rate (threshold = 99th percentile of validation benign scores), with
host-disjoint training, incident-level recall (source host × attack label) and five seeds (42, 7, 13, 101, 2024).

## Repository layout

```
DECISIONS_TIER2.md … TIER5.md   decision rules, fixed before the experiments they govern
v2/                              the pipeline (one Python package, run with python -m v2.<module>)
notebooks/                       the Kaggle notebooks that produced every result
results/                         result files (CSV, JSON, Markdown verdicts, run logs)
requirements.txt
```

## Decision rules

Each file states its hypotheses, metrics, thresholds and the consequence of every outcome for the paper, and was
fixed before the experiments it governs. Later changes are recorded as dated amendments at the end of each file.

| File | Covers | Fixed on |
|---|---|---|
| `DECISIONS_TIER2.md` | H1–H5: rule axioms, label axioms, reproduction of Hindy et al., anomaly baselines, CORAL | 03/10/2026 |
| `DECISIONS_TIER3.md` | H6–H7: size-matched control, logic vs rule-derived data; checks F1–F5; Amendment 1: axiom-weight check (05/10/2026) | 04/10/2026 |
| `DECISIONS_TIER4.md` | H8–H10: matched weights, benign rule points, rule data in gradient boosting; F6–F7 | 14/10/2026 |
| `DECISIONS_TIER5.md` | H11–H13: knowledge-guided networks on CSE-CIC-IDS2018; review changes and Amendment 1 (15/10/2026) | 15/10/2026 |

Shared definitions (primary metric, seeds, operating point, category drop, validity guard) are in
`DECISIONS_TIER2.md` and apply to every later tier unless a file says otherwise. The thresholds in each file are
the ones applied by the matching `v2/tierN_verdicts.py`.

The host-recognition analysis, the first rule experiments and the 0.1% operating point were not fixed in advance.

## The pipeline (`v2/`)

| Module | Role |
|---|---|
| `config.py` | paths and settings; every path can be overridden by an environment variable |
| `stage1_prepare.py` | cleans the corrected CSVs, excludes attempted flows, removes duplicates, builds grouped splits |
| `stage2_windows.py`, `stage2b_beacon.py` | 22 causal host-window features (current and earlier flows only) |
| `lofo.py` | leave-one-category-out folds and the shared evaluation harness |
| `baseline_gbm.py` | LightGBM, with `--host-disjoint`, `--split hostbenign` and fingerprint controls |
| `stage3_autoencoder.py` | benign-only autoencoder |
| `stage4_rules.py` | the five ATT&CK behaviour rules, grounded on benign percentiles |
| `fusion.py`, `stage5_explain.py` | conformal fusion and percentile-evidence explanations |
| `incident_report.py`, `diag_by_source.py`, `final_report.py` | incident-level recall, per-host diagnostics, report |
| `tier2_mlp.py` | neural network: reference, LTN label axioms, LTN rule axioms, rule-derived data |
| `tier2_anomaly.py`, `tier2_coral.py`, `tier2_hindy.py` | Isolation Forest / one-class SVM, CORAL, Hindy et al. reproduction |
| `tier3_matched.py`, `tier3_sweep_report.py` | size-matched control, axiom-weight sweep |
| `tier4_gbm_rules.py` | rule-derived data in gradient boosting |
| `transfer2018.py`, `transfer2018_control.py`, `tier5_nesy2018.py` | transfer to CSE-CIC-IDS2018 |
| `tier2_verdicts.py` … `tier5_verdicts.py` | apply each decision file's rules mechanically and write `TIERn_VERDICTS.md` |

## Data

The datasets are not included. Download:

- **Corrected CIC-IDS2017** (Engelen et al., 2021). The notebooks expect it as the Kaggle dataset
  `nevinthomas05/cicids2017-improved` (5 CSV files).
- **Corrected CSE-CIC-IDS2018** (Liu et al., 2022), for Tiers 1 and 5. The notebooks use the Kaggle dataset
  *Improved CICIDS2017 and CSECICIDS2018* (ernie55ernie).

Run locally by pointing the environment variables at the folders:

| Variable | Meaning | Default |
|---|---|---|
| `NSIDS_RAW` | folder with the corrected CIC-IDS2017 CSVs (searched recursively) | `data/raw` |
| `NSIDS_RAW_2018` | folder with the corrected CSE-CIC-IDS2018 CSVs | none |
| `NSIDS_WORK` | where every stage writes its outputs | `work/` |
| `NSIDS_ATTEMPTED` | `exclude` (default) or `merge` for the "Attempted" flows | `exclude` |
| `NSIDS_2018_BENIGN_RATE` | benign sampling rate for 2018 | 0.05 |

## How to reproduce

**On Kaggle (as in the paper).** Open a notebook from `notebooks/`, set the accelerator to GPU T4, add the
datasets above as inputs, and run all cells. Each notebook writes the exact version of the `v2/` modules it ran,
so it is self-contained. Run them in order:

| Notebook | Produces |
|---|---|
| `01_tier1_core_pipeline` | features, gradient boosting, autoencoder, rules, fusion, host-disjoint and host-benign controls, 2018 transfer |
| `02_tier2_neurosymbolic_and_baselines` | H1, H2, H4, H5: LTN rule and label axioms, Isolation Forest, one-class SVM, CORAL |
| `02b_hindy_reproduction` | H3: reproduction of Hindy et al. |
| `03_tier3_controls` | H6, H7, F1–F5: size-matched control, logic vs rule-derived data |
| `03b_tier3_axiom_weight_sweep` | Tier 3 Amendment 1: axiom weights 5 and 10 |
| `04_tier4` | H8–H10, paired intervals, 0.1% operating point |
| `05_tier5_cse_cic_ids2018` | H11–H13, first run |
| `05b_tier5_amendment1_rerun` | H11–H13 with logit scoring (Amendment 1), as reported in the paper |
| `demo` | one-seed walkthrough with graphs and explained alerts |

**Locally.**

```bash
pip install -r requirements.txt
export NSIDS_RAW=/path/to/cicids2017-corrected
python -m v2.stage1_prepare
python -m v2.stage2_windows
python -m v2.stage2b_beacon
python -m v2.baseline_gbm --views flow --balance --host-disjoint --seeds 42 7 13 101 2024
python -m v2.stage3_autoencoder
python -m v2.stage4_rules --version v1c
python -m v2.tier2_mlp --mode ltn_rules --host-disjoint --seeds 42 7 13 101 2024
python -m v2.tier2_verdicts
```

Each module's docstring lists its options. Training is deterministic, and independent reruns reproduce the
result files exactly.

## Results

`results/<tier>/` holds the files each notebook produced: per-system recall tables (`*.csv`), incident-level
tables (`incidents_*.csv`), the verdicts (`TIERn_VERDICTS.md`) and the raw run logs (`r_*.txt`). The logs are kept
exactly as the runs printed them.

`results/tier5_first_run/` is the Tier 5 run before Amendment 1 (sigmoid scoring). The Amendment 1 rerun, whose
numbers are reported in the paper, writes its files to `results/tier5/` when `05b_tier5_amendment1_rerun` is run.
