# Attack or Attacker

**A leakage-controlled evaluation of neural and neuro-symbolic detection of unseen network attacks**

Machine learning intrusion detectors are often reported to catch attack categories they never saw in training.
This repository tests that claim on the corrected CIC-IDS2017 and CSE-CIC-IDS2018 datasets and finds that, on the
standard benchmark, much of that apparent detection comes from recognising the **attacker's machine** rather than
the **attack**. It contains the full pipeline, the notebooks that produced every result, the decision rules fixed
before each experiment, and all result files.

## Key findings

All numbers are recall on the held-out (unseen) attack category at a fixed **1% false-positive rate**, averaged
over five seeds.

| Finding | Evidence |
|---|---|
| Supervised detection of unseen categories depends on the attacker's host | Removing the held-out category's source hosts from training drops gradient boosting from 0.77 to 0.20 and a neural network from 0.41 to 0.004 |
| The collapse is not just less training data | A size-matched control keeps the attacker hosts but cuts the attack count: the neural network still reaches 0.30 (incident level) |
| Label-free novelty detection is unaffected | A benign-only autoencoder scores 0.80 with and 0.81 without the attacker hosts |
| ATT&CK behaviour rules restore a collapsed network | Injected as Logic Tensor Network axioms, incident-level recall rises from 0.004 to 0.35 (rule-derived training data: 0.45) |
| ...but do not beat the rules used directly | Paired differences against the untrained rules are not significant |
| Logic that restates the labels does nothing | Label axioms (as in earlier neuro-symbolic work) leave recall at 0.002 |
| Knowledge compiled into a network does not transfer | On CSE-CIC-IDS2018 the knowledge-guided networks stay below 0.18; rules grounded on the new network's benign traffic reach 0.48 and a retrained autoencoder 0.80 |
| Operating point matters | A published unseen-attack autoencoder, reproduced exactly, detects 83.6% at its reported threshold but 24.9% at a 1% false-positive rate |

## Evaluation protocol

- **Leave one category out.** Five behaviour categories (denial of service, scan, brute force, bot, web) are held
  out one at a time.
- **Host-disjoint training.** Every flow from the held-out category's source hosts, of any label, is removed from
  training and validation.
- **Fixed false-positive rate.** Thresholds are the 99th percentile of validation benign scores. The achieved rate
  on test benign traffic is reported with every result.
- **Incident-level recall.** An incident is one source host with one attack label, and each incident counts once.
  CIC-IDS2017 has only 18 incidents from 6 hosts.
- **Decision rules fixed in advance.** Thirteen hypotheses, each with its metric, threshold and consequence
  written down before the experiment ran.

## Pipeline

```mermaid
flowchart LR
    A[Corrected flows<br/>2017 and 2018] --> B[Clean: exclude attempted flows,<br/>remove duplicates, grouped splits]
    B --> C[101 features:<br/>79 per flow + 22 causal host-window]
    C --> D[Gradient boosting]
    C --> E[Benign-only autoencoder]
    C --> F[ATT&CK rules<br/>fuzzy, untrained]
    C --> G[Neural network<br/>with rule knowledge]
    F -- axioms or<br/>rule-derived data --> G
    D --> H[Conformal fusion<br/>1% FPR threshold]
    E --> H
    H --> I[Alert + percentile evidence]
    F -. explanation .-> I
```

The five rules (scan, brute force, beacon, flood, fan-in) are written from MITRE ATT&CK techniques. Each predicate
is a percentile of the protected network's own benign traffic, so "high" always means unusually high for that
network.

## Repository layout

```
DECISIONS_TIER2.md ... TIER5.md   decision rules, fixed before the experiments they govern
v2/                               the pipeline (one Python package, run with python -m v2.<module>)
notebooks/                        the Kaggle notebooks that produced every result
results/                          result files (CSV, JSON, Markdown verdicts, run logs)
requirements.txt
```

## Decision rules

Each file states its hypotheses, metrics, thresholds and the consequence of every outcome, and was fixed before
the experiments it governs. Later changes are recorded as dated amendments at the end of each file.

| File | Covers | Fixed on |
|---|---|---|
| `DECISIONS_TIER2.md` | H1-H5: rule axioms, label axioms, reproduction of Hindy et al., anomaly baselines, CORAL | 03/10/2026 |
| `DECISIONS_TIER3.md` | H6-H7: size-matched control, logic vs rule-derived data, checks F1-F5, Amendment 1: axiom-weight check (05/10/2026) | 04/10/2026 |
| `DECISIONS_TIER4.md` | H8-H10: matched weights, benign rule points, rule data in gradient boosting, F6-F7 | 14/10/2026 |
| `DECISIONS_TIER5.md` | H11-H13: knowledge-guided networks on CSE-CIC-IDS2018, review changes and Amendment 1 (15/10/2026) | 15/10/2026 |

Shared definitions (primary metric, seeds, operating point, category drop, validity guard) are in
`DECISIONS_TIER2.md` and apply to every later tier unless a file says otherwise. The thresholds in each file are
the ones applied by the matching `v2/tierN_verdicts.py`. The host-recognition analysis, the first rule experiments
and the 0.1% operating point were not fixed in advance.

| Hypothesis | Outcome |
|---|---|
| H1 rule axioms help a host-disjoint network | Supported (gain 0.35) |
| H2 label axioms help | Not supported |
| H3 reproduce Hindy et al. | Succeeded (7 of 7 values within 0.3 points) |
| H4 Isolation Forest, one-class SVM | 0.32 and 0.80 |
| H5 CORAL domain adaptation helps transfer | Not supported |
| H6 collapse is data loss | Data for gradient boosting, host shortcut for the network |
| H7, H8 logic vs rule-derived data | Data better at weight 1, logic at weight 10 |
| H9 benign rule points matter | Logic needs them, rule-derived data does not |
| H10 rule-derived data helps gradient boosting | Not supported |
| H11-H13 knowledge-guided networks transfer to 2018 | Not supported |

## The pipeline modules (`v2/`)

| Module | Role |
|---|---|
| `config.py` | paths and settings, every path can be overridden by an environment variable |
| `stage1_prepare.py` | cleans the corrected CSVs, excludes attempted flows, removes duplicates, builds grouped splits |
| `stage2_windows.py`, `stage2b_beacon.py` | 22 causal host-window features (current and earlier flows only) |
| `lofo.py` | leave-one-category-out folds and the shared evaluation harness |
| `baseline_gbm.py` | LightGBM, with `--host-disjoint`, `--split hostbenign` and fingerprint controls |
| `stage3_autoencoder.py` | benign-only autoencoder |
| `stage4_rules.py` | the five ATT&CK behaviour rules, grounded on benign percentiles |
| `fusion.py`, `stage5_explain.py` | conformal fusion and percentile-evidence explanations |
| `incident_report.py`, `diag_by_source.py`, `final_report.py` | incident-level recall, per-host diagnostics, report |
| `tier2_mlp.py` | neural network: reference, LTN label axioms, LTN rule axioms, rule-derived data |
| `tier2_anomaly.py`, `tier2_coral.py`, `tier2_hindy.py` | Isolation Forest and one-class SVM, CORAL, Hindy et al. reproduction |
| `tier3_matched.py`, `tier3_sweep_report.py` | size-matched control, axiom-weight sweep |
| `tier4_gbm_rules.py` | rule-derived data in gradient boosting |
| `transfer2018.py`, `transfer2018_control.py`, `tier5_nesy2018.py` | transfer to CSE-CIC-IDS2018 |
| `tier2_verdicts.py` ... `tier5_verdicts.py` | apply each decision file's rules and write `TIERn_VERDICTS.md` |

## Data

The datasets are not included.

- **Corrected CIC-IDS2017** (Engelen et al., 2021). The notebooks expect it as the Kaggle dataset
  `nevinthomas05/cicids2017-improved` (5 CSV files).
- **Corrected CSE-CIC-IDS2018** (Liu et al., 2022), needed for Tiers 1 and 5. The notebooks use the Kaggle dataset
  *Improved CICIDS2017 and CSECICIDS2018* (ernie55ernie).

To run locally, point these environment variables at the folders:

| Variable | Meaning | Default |
|---|---|---|
| `NSIDS_RAW` | folder with the corrected CIC-IDS2017 CSVs (searched recursively) | `data/raw` |
| `NSIDS_RAW_2018` | folder with the corrected CSE-CIC-IDS2018 CSVs | none |
| `NSIDS_WORK` | where every stage writes its outputs | `work/` |
| `NSIDS_ATTEMPTED` | `exclude` (default) or `merge` for the "Attempted" flows | `exclude` |
| `NSIDS_2018_BENIGN_RATE` | benign sampling rate for 2018 | 0.05 |

## How to reproduce

**On Kaggle (as in the paper).** Open a notebook from `notebooks/`, set the accelerator to GPU T4, add the datasets
above as inputs and run all cells. Each notebook writes the exact version of the `v2/` modules it ran, so it is
self-contained. Run them in order:

| Notebook | Produces | Runtime |
|---|---|---|
| `01_tier1_core_pipeline` | features, gradient boosting, autoencoder, rules, fusion, host-disjoint and host-benign controls, 2018 transfer | 4-5 h |
| `02_tier2_neurosymbolic_and_baselines` | H1, H2, H4, H5 | 5-6 h |
| `02b_hindy_reproduction` | H3 | minutes |
| `03_tier3_controls` | H6, H7, F1-F5 | 5-6 h |
| `03b_tier3_axiom_weight_sweep` | Tier 3 Amendment 1: axiom weights 5 and 10 | 2 h |
| `04_tier4` | H8-H10, paired intervals, 0.1% operating point | 5-6 h |
| `05_tier5_cse_cic_ids2018` | H11-H13, first run | 4-5 h |
| `05b_tier5_amendment1_rerun` | H11-H13 with logit scoring (Amendment 1), as reported in the paper | 4-5 h |
| `demo` | one-seed walkthrough with graphs and explained alerts | 15 min |

To see the main result quickly, run `demo.ipynb`. It needs only the CIC-IDS2017 dataset and shows the attacker
effect, how thresholds are set, detection curves and explained alerts for one seed.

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

Each module's docstring lists its options. Training is deterministic, and independent reruns reproduce the result
files exactly.

## Results

`results/<tier>/` holds the files each notebook produced: per-system recall tables (`*.csv`), incident-level tables
(`incidents_*.csv`), the verdicts (`TIERn_VERDICTS.md`) and the raw run logs (`r_*.txt`). The logs are kept exactly
as the runs printed them. A good starting point is `results/tier1/FINAL_REPORT.md`.

`results/tier5_first_run/` is the Tier 5 run before Amendment 1 (sigmoid scoring). The Amendment 1 rerun, whose
numbers are reported in the paper, writes its files to `results/tier5/` when `05b_tier5_amendment1_rerun` is run.

## Limitations

Both datasets come from one laboratory family. CIC-IDS2017 offers only 18 attack incidents from six hosts, and one
gateway is behind 12 of them, so bootstrap intervals over incidents are optimistic. The 0.1% operating point
analysis was added after the main results.

## Citation

The paper is currently under review. Citation details will be added here once it is published.
