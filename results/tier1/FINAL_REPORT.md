# Final report — neuro-symbolic zero-day IDS (v2)

Seeds used (common to all systems): [7, 13, 42, 101, 2024]  
Protocol: category-level leave-one-out, grouped 5-tuple split, corrected labels, threshold from validation benign at 1% FPR.

## 1. Detection — recall@1% (mean ± std over seeds)

| system                                                           | Bot           | BruteForce    | DoS           | Scan          | Web           | macro         |   achieved FPR |
|:-----------------------------------------------------------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|---------------:|
| Fused detector (GBM flow bal + GBM flow+window + AE flow+window) | 0.064 ± 0.076 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.970 ± 0.005 | 1.000 ± 0.000 | 0.807 ± 0.015 |         0.0125 |
| GBM flow, balanced (supervised)                                  | 0.350 ± 0.284 | 0.460 ± 0.254 | 0.969 ± 0.032 | 0.070 ± 0.004 | 0.812 ± 0.320 | 0.532 ± 0.130 |         0.0119 |
| GBM flow + window (supervised)                                   | 0.058 ± 0.003 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.785 ± 0.380 | 1.000 ± 0.000 | 0.769 ± 0.076 |         0.0123 |
| Autoencoder flow + window (label-free)                           | 0.048 ± 0.008 | 1.000 ± 0.000 | 1.000 ± 0.001 | 0.958 ± 0.034 | 0.990 ± 0.000 | 0.799 ± 0.007 |         0.0126 |
| Autoencoder flow only (label-free)                               | 0.059 ± 0.001 | 0.001 ± 0.000 | 0.202 ± 0.142 | 0.818 ± 0.056 | 0.000 ± 0.000 | 0.216 ± 0.033 |         0.0123 |
| Rules v1c alone (label-free, untrained)                          | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.976 ± 0.000 | 0.677 ± 0.010 | 0.000 ± 0.000 | 0.331 ± 0.002 |         0.0102 |
| Rules v2 alone (Beacon2, post-hoc)                               | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.976 ± 0.000 | 0.677 ± 0.010 | 0.000 ± 0.000 | 0.331 ± 0.002 |         0.0102 |
| Fused + rules v2                                                 | 0.023 ± 0.019 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.967 ± 0.013 | 1.000 ± 0.000 | 0.798 ± 0.004 |         0.0123 |
| Label-free: AE + rules v2                                        | 0.030 ± 0.010 | 0.979 ± 0.037 | 1.000 ± 0.001 | 0.962 ± 0.027 | 0.912 ± 0.166 | 0.776 ± 0.032 |         0.0129 |

## 1b. Diagnostic — recall at exactly 1% FPR on test benign (NOT deployable)

Threshold chosen on the test benign scores themselves. Use only to compare ranking quality across seeds when the achieved FPR in table 1 drifts from 1%.

| system                                                           | Bot           | BruteForce    | DoS           | Scan          | Web           |   macro |
|:-----------------------------------------------------------------|:--------------|:--------------|:--------------|:--------------|:--------------|--------:|
| Fused detector (GBM flow bal + GBM flow+window + AE flow+window) | 0.063 ± 0.078 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.899 ± 0.134 | 1.000 ± 0.000 |   0.792 |
| GBM flow, balanced (supervised)                                  | 0.253 ± 0.310 | 0.460 ± 0.253 | 0.957 ± 0.051 | 0.068 ± 0.004 | 0.808 ± 0.318 |   0.509 |
| GBM flow + window (supervised)                                   | 0.044 ± 0.025 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.756 ± 0.368 | 1.000 ± 0.000 |   0.76  |
| Autoencoder flow + window (label-free)                           | 0.038 ± 0.019 | 0.996 ± 0.006 | 0.995 ± 0.011 | 0.925 ± 0.057 | 0.844 ± 0.316 |   0.76  |
| Autoencoder flow only (label-free)                               | 0.048 ± 0.021 | 0.001 ± 0.001 | 0.089 ± 0.077 | 0.678 ± 0.326 | 0.000 ± 0.000 |   0.163 |
| Rules v1c alone (label-free, untrained)                          | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.976 ± 0.000 | 0.677 ± 0.010 | 0.000 ± 0.000 |   0.331 |
| Rules v2 alone (Beacon2, post-hoc)                               | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.976 ± 0.000 | 0.677 ± 0.010 | 0.000 ± 0.000 |   0.331 |
| Fused + rules v2                                                 | 0.024 ± 0.019 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.802 ± 0.214 | 1.000 ± 0.000 |   0.765 |
| Label-free: AE + rules v2                                        | 0.020 ± 0.014 | 0.958 ± 0.037 | 0.998 ± 0.003 | 0.898 ± 0.096 | 0.825 ± 0.313 |   0.74  |

### Achieved test-benign FPR per seed (target 0.0100)

| system                                                           |   seed 7 |   seed 13 |   seed 42 |   seed 101 |   seed 2024 |
|:-----------------------------------------------------------------|---------:|----------:|----------:|-----------:|------------:|
| Fused detector (GBM flow bal + GBM flow+window + AE flow+window) |   0.0164 |    0.0181 |    0.009  |     0.0091 |      0.0099 |
| GBM flow, balanced (supervised)                                  |   0.0153 |    0.0156 |    0.0096 |     0.0091 |      0.01   |
| GBM flow + window (supervised)                                   |   0.0161 |    0.0159 |    0.0099 |     0.0095 |      0.0101 |
| Autoencoder flow + window (label-free)                           |   0.0173 |    0.0175 |    0.0081 |     0.009  |      0.0111 |
| Autoencoder flow only (label-free)                               |   0.0163 |    0.0182 |    0.0077 |     0.0088 |      0.0107 |
| Rules v1c alone (label-free, untrained)                          |   0.0101 |    0.0103 |    0.0097 |     0.0104 |      0.0105 |
| Rules v2 alone (Beacon2, post-hoc)                               |   0.0101 |    0.0103 |    0.0097 |     0.0104 |      0.0105 |
| Fused + rules v2                                                 |   0.0156 |    0.0173 |    0.0086 |     0.0096 |      0.0103 |
| Label-free: AE + rules v2                                        |   0.0167 |    0.018  |    0.0086 |     0.0098 |      0.0115 |

## 1c. Shortcut controls (same balanced GBM as table 1) — recall@1%, seeds [7, 13, 42, 101, 2024]

Top pair: fingerprint features in vs out. Bottom pair: 3 host statistics vs the full 101 features.

| system                                          | Bot           | BruteForce    | DoS           | Scan          | Web           | macro         |   achieved FPR |
|:------------------------------------------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|---------------:|
| GBM flow, balanced, WITH 3 fingerprint features | 0.726 ± 0.121 | 0.360 ± 0.294 | 0.973 ± 0.034 | 0.380 ± 0.306 | 0.962 ± 0.028 | 0.680 ± 0.086 |         0.012  |
| GBM flow, balanced, without (as in table 1)     | 0.350 ± 0.284 | 0.460 ± 0.254 | 0.969 ± 0.032 | 0.070 ± 0.004 | 0.812 ± 0.320 | 0.532 ± 0.130 |         0.0119 |
| GBM on 3 host statistics only                   | 0.011 ± 0.011 | 1.000 ± 0.000 | 0.838 ± 0.362 | 0.341 ± 0.250 | 1.000 ± 0.000 | 0.638 ± 0.069 |         0.0122 |
| GBM flow + window (101 features, as in table 1) | 0.058 ± 0.003 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.785 ± 0.380 | 1.000 ± 0.000 | 0.769 ± 0.076 |         0.0123 |

## 1d. Host-disjoint leave-one-out — recall@1%, seeds [7, 13, 42, 101, 2024]

Every flow from the held-out unit's source hosts is removed from training; a detector cannot succeed by recognising the attacker's machine. Compare with table 1.

| system                    | Bot           | BruteForce    | DoS           | Scan          | Web           | macro         |   achieved FPR |
|:--------------------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|---------------:|
| GBM flow, balanced        | 0.616 ± 0.324 | 0.573 ± 0.000 | 0.169 ± 0.212 | 0.027 ± 0.024 | 0.000 ± 0.000 | 0.277 ± 0.099 |         0.0137 |
| GBM flow + window         | 0.039 ± 0.023 | 0.573 ± 0.001 | 0.020 ± 0.007 | 0.026 ± 0.024 | 0.325 ± 0.446 | 0.197 ± 0.082 |         0.013  |
| Autoencoder flow + window | 0.052 ± 0.009 | 1.000 ± 0.000 | 0.999 ± 0.003 | 1.000 ± 0.000 | 0.985 ± 0.009 | 0.807 ± 0.002 |         0.0194 |
| Fused detector            | 0.202 ± 0.332 | 0.988 ± 0.007 | 0.974 ± 0.047 | 0.999 ± 0.001 | 0.790 ± 0.378 | 0.791 ± 0.115 |         0.0157 |

## 1e. Host-split sensitivity — recall@1%, seeds [7, 13, 42, 101, 2024]

Validation and test BENIGN come from different source hosts; checks whether the 1% FPR threshold holds on machines it was never calibrated on. Compare achieved FPR with table 1.

| system                    | Bot           | BruteForce    | DoS           | Scan          | Web           | macro         |   achieved FPR |
|:--------------------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|---------------:|
| GBM flow, balanced        | 0.000 ± 0.001 | 0.229 ± 0.313 | 0.794 ± 0.135 | 0.066 ± 0.023 | 0.612 ± 0.466 | 0.340 ± 0.126 |         0.1588 |
| GBM flow + window         | 0.026 ± 0.027 | 1.000 ± 0.000 | 0.880 ± 0.269 | 0.438 ± 0.431 | 1.000 ± 0.000 | 0.669 ± 0.119 |         0.2076 |
| Autoencoder flow + window | 0.034 ± 0.024 | 0.898 ± 0.210 | 0.891 ± 0.240 | 0.867 ± 0.213 | 0.817 ± 0.297 | 0.701 ± 0.132 |         0.2011 |
| Fused detector            | 0.022 ± 0.021 | 1.000 ± 0.000 | 0.931 ± 0.155 | 0.804 ± 0.319 | 1.000 ± 0.000 | 0.751 ± 0.097 |         0.2031 |

## 1f. Incident-level results (incident = source host x attack label)

flow_recall treats flows as independent; incident_recall weighs each incident once; the CI resamples incidents. 'single incident' = no confidence statement possible.

| system                      | heldout    |   flow_recall |   incident_recall | ci95_over_incidents   |   n_incidents |   n_hosts | source_types    |   min_incident_recall |   max_incident_recall |
|:----------------------------|:-----------|--------------:|------------------:|:----------------------|--------------:|----------:|:----------------|----------------------:|----------------------:|
| fuse_all                    | Bot        |        0.0644 |            0.0651 | [0.038, 0.093]        |             5 |         5 | mixed           |                0.0188 |                0.1193 |
| fuse_all                    | BruteForce |        1      |            1      | [1.000, 1.000]        |             2 |         1 | dedicated       |                1      |                1      |
| fuse_all                    | DoS        |        1      |            1      | [1.000, 1.000]        |             5 |         1 | dedicated       |                0.9999 |                1      |
| fuse_all                    | Scan       |        0.9699 |            0.9864 | [0.963, 1.000]        |             3 |         2 | dedicated/mixed |                0.9625 |                1      |
| fuse_all                    | Web        |        1      |            1      | [1.000, 1.000]        |             3 |         1 | dedicated       |                1      |                1      |
| gbm_flow_category_bal       | Bot        |        0.35   |            0.3488 | [0.304, 0.398]        |             5 |         5 | mixed           |                0.2861 |                0.4393 |
| gbm_flow_category_bal       | BruteForce |        0.4596 |            0.4012 | [0.000, 0.802]        |             2 |         1 | dedicated       |                0.0003 |                0.802  |
| gbm_flow_category_bal       | DoS        |        0.969  |            0.8319 | [0.696, 0.967]        |             5 |         1 | dedicated       |                0.6225 |                1      |
| gbm_flow_category_bal       | Scan       |        0.0699 |            0.0506 | [0.000, 0.085]        |             3 |         2 | dedicated/mixed |                0      |                0.0847 |
| gbm_flow_category_bal       | Web        |        0.8115 |            0.825  | [0.769, 0.911]        |             3 |         1 | dedicated       |                0.7692 |                0.9111 |
| gbm_flow+window_category    | Bot        |        0.0584 |            0.0602 | [0.051, 0.069]        |             5 |         5 | mixed           |                0.0455 |                0.0716 |
| gbm_flow+window_category    | BruteForce |        1      |            1      | [1.000, 1.000]        |             2 |         1 | dedicated       |                1      |                1      |
| gbm_flow+window_category    | DoS        |        1      |            1      | [1.000, 1.000]        |             5 |         1 | dedicated       |                1      |                1      |
| gbm_flow+window_category    | Scan       |        0.7849 |            0.6792 | [0.396, 0.874]        |             3 |         2 | dedicated/mixed |                0.3957 |                0.8743 |
| gbm_flow+window_category    | Web        |        1      |            1      | [1.000, 1.000]        |             3 |         1 | dedicated       |                1      |                1      |
| ae_flow+window_category     | Bot        |        0.0476 |            0.0492 | [0.034, 0.065]        |             5 |         5 | mixed           |                0.0256 |                0.0734 |
| ae_flow+window_category     | BruteForce |        1      |            1      | [1.000, 1.000]        |             2 |         1 | dedicated       |                1      |                1      |
| ae_flow+window_category     | DoS        |        0.9996 |            0.9973 | [0.992, 1.000]        |             5 |         1 | dedicated       |                0.9876 |                1      |
| ae_flow+window_category     | Scan       |        0.9575 |            0.9806 | [0.947, 1.000]        |             3 |         2 | dedicated/mixed |                0.9472 |                1      |
| ae_flow+window_category     | Web        |        0.9904 |            0.9954 | [0.986, 1.000]        |             3 |         1 | dedicated       |                0.9863 |                1      |
| rules_v1c_category          | Bot        |        0      |            0      | [0.000, 0.000]        |             5 |         5 | mixed           |                0      |                0      |
| rules_v1c_category          | BruteForce |        0      |            0      | [0.000, 0.000]        |             2 |         1 | dedicated       |                0      |                0      |
| rules_v1c_category          | DoS        |        0.9759 |            0.6549 | [0.283, 0.981]        |             5 |         1 | dedicated       |                0.0281 |                0.9972 |
| rules_v1c_category          | Scan       |        0.6767 |            0.6345 | [0.146, 0.947]        |             3 |         2 | dedicated/mixed |                0.1457 |                0.9468 |
| rules_v1c_category          | Web        |        0      |            0      | [0.000, 0.000]        |             3 |         1 | dedicated       |                0      |                0      |
| fuse_all_hd                 | Bot        |        0.2016 |            0.2023 | [0.195, 0.210]        |             5 |         5 | mixed           |                0.1897 |                0.2115 |
| fuse_all_hd                 | BruteForce |        0.9881 |            0.9861 | [0.973, 1.000]        |             2 |         1 | dedicated       |                0.9727 |                0.9995 |
| fuse_all_hd                 | DoS        |        0.9741 |            0.9449 | [0.857, 0.997]        |             5 |         1 | dedicated       |                0.7656 |                1      |
| fuse_all_hd                 | Scan       |        0.9992 |            0.9995 | [0.999, 1.000]        |             3 |         2 | dedicated/mixed |                0.9991 |                1      |
| fuse_all_hd                 | Web        |        0.7904 |            0.8376 | [0.762, 0.985]        |             3 |         1 | dedicated       |                0.7616 |                0.9846 |
| gbm_flow_category_bal_hd    | Bot        |        0.6158 |            0.6122 | [0.591, 0.634]        |             5 |         5 | mixed           |                0.5762 |                0.6436 |
| gbm_flow_category_bal_hd    | BruteForce |        0.5733 |            0.5005 | [0.001, 1.000]        |             2 |         1 | dedicated       |                0.0009 |                1      |
| gbm_flow_category_bal_hd    | DoS        |        0.1689 |            0.2146 | [0.090, 0.357]        |             5 |         1 | dedicated       |                0.0487 |                0.4359 |
| gbm_flow_category_bal_hd    | Scan       |        0.0253 |            0.0175 | [0.000, 0.027]        |             3 |         2 | dedicated/mixed |                0      |                0.0272 |
| gbm_flow_category_bal_hd    | Web        |        0      |            0      | [0.000, 0.000]        |             3 |         1 | dedicated       |                0      |                0      |
| gbm_flow+window_category_hd | Bot        |        0.0394 |            0.0408 | [0.032, 0.050]        |             5 |         5 | mixed           |                0.0291 |                0.055  |
| gbm_flow+window_category_hd | BruteForce |        0.5726 |            0.4998 | [0.001, 0.999]        |             2 |         1 | dedicated       |                0.0007 |                0.9989 |
| gbm_flow+window_category_hd | DoS        |        0.0202 |            0.2972 | [0.003, 0.610]        |             5 |         1 | dedicated       |                0.0012 |                0.7851 |
| gbm_flow+window_category_hd | Scan       |        0.0257 |            0.0231 | [0.000, 0.049]        |             3 |         2 | dedicated/mixed |                0      |                0.0495 |
| gbm_flow+window_category_hd | Web        |        0.325  |            0.2549 | [0.031, 0.367]        |             3 |         1 | dedicated       |                0.0308 |                0.3671 |
| ae_flow+window_category_hd  | Bot        |        0.0522 |            0.0539 | [0.041, 0.067]        |             5 |         5 | mixed           |                0.0342 |                0.0734 |
| ae_flow+window_category_hd  | BruteForce |        1      |            1      | [1.000, 1.000]        |             2 |         1 | dedicated       |                1      |                1      |
| ae_flow+window_category_hd  | DoS        |        0.9985 |            0.9935 | [0.981, 1.000]        |             5 |         1 | dedicated       |                0.9687 |                1      |
| ae_flow+window_category_hd  | Scan       |        1      |            1      | [1.000, 1.000]        |             3 |         2 | dedicated/mixed |                1      |                1      |
| ae_flow+window_category_hd  | Web        |        0.9846 |            0.9871 | [0.978, 1.000]        |             3 |         1 | dedicated       |                0.9778 |                1      |
| fuse_all_hb                 | Bot        |        0.0217 |            0.0221 | [0.013, 0.030]        |             5 |         5 | mixed           |                0.0051 |                0.033  |
| fuse_all_hb                 | BruteForce |        1      |            1      | [1.000, 1.000]        |             2 |         1 | dedicated       |                0.9999 |                1      |
| fuse_all_hb                 | DoS        |        0.9307 |            0.9616 | [0.921, 0.994]        |             5 |         1 | dedicated       |                0.886  |                1      |
| fuse_all_hb                 | Scan       |        0.8041 |            0.8951 | [0.773, 1.000]        |             3 |         2 | dedicated/mixed |                0.7728 |                1      |
| fuse_all_hb                 | Web        |        1      |            1      | [1.000, 1.000]        |             3 |         1 | dedicated       |                1      |                1      |

| system                      |   macro_flow_recall |   macro_incident_recall |   flow_weighted_recall |   total_incidents |   total_hosts |
|:----------------------------|--------------------:|------------------------:|-----------------------:|------------------:|--------------:|
| fuse_all                    |              0.8069 |                  0.8103 |                 0.9967 |                18 |             6 |
| gbm_flow_category_bal       |              0.532  |                  0.4915 |                 0.9303 |                18 |             6 |
| gbm_flow+window_category    |              0.7687 |                  0.7479 |                 0.9917 |                18 |             6 |
| ae_flow+window_category     |              0.799  |                  0.8045 |                 0.996  |                18 |             6 |
| rules_v1c_category          |              0.3305 |                  0.2579 |                 0.9409 |                18 |             6 |
| fuse_all_hd                 |              0.7907 |                  0.7941 |                 0.9731 |                18 |             6 |
| gbm_flow_category_bal_hd    |              0.2767 |                  0.269  |                 0.1761 |                18 |             6 |
| gbm_flow+window_category_hd |              0.1966 |                  0.2232 |                 0.0341 |                18 |             6 |
| ae_flow+window_category_hd  |              0.8071 |                  0.8069 |                 0.9961 |                18 |             6 |
| fuse_all_hb                 |              0.7513 |                  0.7758 |                 0.9266 |                18 |             6 |

## 2. Recall @ 1% FPR by source type (pooled over seeds)

`dedicated` = host that sends <5% benign traffic (the attacker box); `mixed` = ordinary / compromised host. Mixed-host rows are the realistic zero-day case.

| system                                                           |   Bot (mixed) |   BruteForce (dedicated) |   DoS (dedicated) |   Scan (dedicated) |   Scan (mixed) |   Web (dedicated) |
|:-----------------------------------------------------------------|--------------:|-------------------------:|------------------:|-------------------:|---------------:|------------------:|
| Fused detector (GBM flow bal + GBM flow+window + AE flow+window) |         0.064 |                    1     |             1     |              0.997 |          0.963 |             1     |
| GBM flow, balanced (supervised)                                  |         0.35  |                    0.46  |             0.969 |              0.08  |          0.067 |             0.812 |
| GBM flow + window (supervised)                                   |         0.058 |                    1     |             1     |              0.847 |          0.768 |             1     |
| Autoencoder flow + window (label-free)                           |         0.048 |                    1     |             1     |              0.995 |          0.947 |             0.99  |
| Autoencoder flow only (label-free)                               |         0.059 |                    0.001 |             0.202 |              0.598 |          0.879 |             0     |
| Rules v1c alone (label-free, untrained)                          |         0     |                    0     |             0.976 |              0.191 |          0.811 |             0     |
| Rules v2 alone (Beacon2, post-hoc)                               |         0     |                    0     |             0.976 |              0.191 |          0.811 |             0     |
| Fused + rules v2                                                 |         0.023 |                    1     |             1     |              0.979 |          0.964 |             1     |
| Label-free: AE + rules v2                                        |         0.03  |                    0.979 |             1     |              0.982 |          0.957 |             0.912 |

## 3. Explanation layer (rules v1c on fused alerts)

coverage = share of alerts with a rule-level reason; correct = share of those whose rule matches the expected behaviour (fixed before running). BENIGN row = false alarms.

| heldout    |   alerts |   coverage |   correct_of_explained |
|:-----------|---------:|-----------:|-----------------------:|
| BENIGN     |   2725.8 |      0.28  |                nan     |
| Bot        |     47.4 |      0.016 |                  1     |
| BruteForce |   6933   |      0     |                nan     |
| DoS        | 266777   |      0.978 |                  0.642 |
| Scan       |   7463.6 |      0.855 |                  0.99  |
| Web        |    104   |      0     |                nan     |

## 4. CSE-CIC-IDS2018 transfer (trained on 2017, frozen)

recall/fpr: thresholds calibrated on 2018 benign only. frozen_*: 2017 thresholds carried over unchanged (calibration drift).

| scenario   | system          | category   |   recall |   fpr |   frozen_recall |   frozen_fpr |      n |
|:-----------|:----------------|:-----------|---------:|------:|----------------:|-------------:|-------:|
| A          | ae_flow+window  | Bot        |    0     | 0.01  |           1     |        0.637 | 142921 |
| A          | ae_flow+window  | BruteForce |    0     | 0.01  |           0.998 |        0.637 |  94197 |
| A          | ae_flow+window  | DoS        |    0.001 | 0.01  |           1     |        0.637 | 631049 |
| A          | ae_flow+window  | Scan       |    0.399 | 0.01  |           0.955 |        0.637 |  14374 |
| A          | ae_flow+window  | Web        |    0.007 | 0.01  |           1     |        0.637 |    283 |
| A          | fuse4_v2        | Bot        |    0.028 | 0.01  |         nan     |      nan     | 142921 |
| A          | fuse4_v2        | BruteForce |    0.998 | 0.01  |         nan     |      nan     |  94197 |
| A          | fuse4_v2        | DoS        |    0.999 | 0.01  |         nan     |      nan     | 631049 |
| A          | fuse4_v2        | Scan       |    0.358 | 0.01  |         nan     |      nan     |  14374 |
| A          | fuse4_v2        | Web        |    0.495 | 0.01  |         nan     |      nan     |    283 |
| A          | fuse_all        | Bot        |    0.03  | 0.01  |         nan     |      nan     | 142921 |
| A          | fuse_all        | BruteForce |    0.906 | 0.01  |         nan     |      nan     |  94197 |
| A          | fuse_all        | DoS        |    0.979 | 0.01  |         nan     |      nan     | 631049 |
| A          | fuse_all        | Scan       |    0.376 | 0.01  |         nan     |      nan     |  14374 |
| A          | fuse_all        | Web        |    0.601 | 0.01  |         nan     |      nan     |    283 |
| A          | gbm_flow+window | Bot        |    0.048 | 0.01  |           1     |        0.4   | 142921 |
| A          | gbm_flow+window | BruteForce |    0.916 | 0.01  |           1     |        0.4   |  94197 |
| A          | gbm_flow+window | DoS        |    0.999 | 0.01  |           1     |        0.4   | 631049 |
| A          | gbm_flow+window | Scan       |    0.074 | 0.01  |           0.982 |        0.4   |  14374 |
| A          | gbm_flow+window | Web        |    0.228 | 0.01  |           1     |        0.4   |    283 |
| A          | gbm_flow_bal    | Bot        |    0.104 | 0.008 |           1     |        0.189 | 142921 |
| A          | gbm_flow_bal    | BruteForce |    0     | 0.008 |           0.86  |        0.189 |  94197 |
| A          | gbm_flow_bal    | DoS        |    0.014 | 0.008 |           0.416 |        0.189 | 631049 |
| A          | gbm_flow_bal    | Scan       |    0.141 | 0.008 |           0.799 |        0.189 |  14374 |
| A          | gbm_flow_bal    | Web        |    0.853 | 0.008 |           0.984 |        0.189 |    283 |
| A          | rules_v1c       | Bot        |    0.356 | 0.01  |         nan     |      nan     | 142921 |
| A          | rules_v1c       | BruteForce |    0.998 | 0.01  |         nan     |      nan     |  94197 |
| A          | rules_v1c       | DoS        |    0.994 | 0.01  |         nan     |      nan     | 631049 |
| A          | rules_v1c       | Scan       |    0.053 | 0.01  |         nan     |      nan     |  14374 |
| A          | rules_v1c       | Web        |    0     | 0.01  |         nan     |      nan     |    283 |
| A          | rules_v2        | Bot        |    0.393 | 0.01  |         nan     |      nan     | 142921 |
| A          | rules_v2        | BruteForce |    0.998 | 0.01  |         nan     |      nan     |  94197 |
| A          | rules_v2        | DoS        |    0.993 | 0.01  |         nan     |      nan     | 631049 |
| A          | rules_v2        | Scan       |    0.052 | 0.01  |         nan     |      nan     |  14374 |
| A          | rules_v2        | Web        |    0     | 0.01  |         nan     |      nan     |    283 |
| B          | ae_flow+window  | Bot        |    0     | 0.01  |           1     |        0.637 | 142921 |
| B          | ae_flow+window  | BruteForce |    0     | 0.01  |           0.998 |        0.637 |  94197 |
| B          | ae_flow+window  | DoS        |    0.001 | 0.01  |           1     |        0.637 | 631049 |
| B          | ae_flow+window  | Scan       |    0.399 | 0.01  |           0.955 |        0.637 |  14374 |
| B          | ae_flow+window  | Web        |    0.007 | 0.01  |           1     |        0.637 |    283 |
| B          | fuse4_v2        | Bot        |    0.033 | 0.01  |         nan     |      nan     | 142921 |
| B          | fuse4_v2        | BruteForce |    0.998 | 0.01  |         nan     |      nan     |  94197 |
| B          | fuse4_v2        | DoS        |    0.992 | 0.01  |         nan     |      nan     | 631049 |
| B          | fuse4_v2        | Scan       |    0.392 | 0.01  |         nan     |      nan     |  14374 |
| B          | fuse4_v2        | Web        |    0     | 0.01  |         nan     |      nan     |    283 |
| B          | fuse_all        | Bot        |    0.033 | 0.01  |         nan     |      nan     | 142921 |
| B          | fuse_all        | BruteForce |    0.895 | 0.01  |         nan     |      nan     |  94197 |
| B          | fuse_all        | DoS        |    0.001 | 0.01  |         nan     |      nan     | 631049 |
| B          | fuse_all        | Scan       |    0.389 | 0.01  |         nan     |      nan     |  14374 |
| B          | fuse_all        | Web        |    0     | 0.01  |         nan     |      nan     |    283 |
| B          | gbm_flow+window | Bot        |    0.048 | 0.01  |           0.087 |        0.394 | 142921 |
| B          | gbm_flow+window | BruteForce |    0.992 | 0.01  |           1     |        0.403 |  94197 |
| B          | gbm_flow+window | DoS        |    0     | 0.01  |           1     |        0.423 | 631049 |
| B          | gbm_flow+window | Scan       |    0     | 0.01  |           0.649 |        0.405 |  14374 |
| B          | gbm_flow+window | Web        |    0.001 | 0.01  |           1     |        0.403 |    283 |
| B          | gbm_flow_bal    | Bot        |    0     | 0.005 |           0.987 |        0.182 | 142921 |
| B          | gbm_flow_bal    | BruteForce |    0     | 0.009 |           0.171 |        0.148 |  94197 |
| B          | gbm_flow_bal    | DoS        |    0     | 0.01  |           0.101 |        0.209 | 631049 |
| B          | gbm_flow_bal    | Scan       |    0.205 | 0.008 |           0.316 |        0.147 |  14374 |
| B          | gbm_flow_bal    | Web        |    0     | 0.008 |           0.77  |        0.204 |    283 |
| B          | rules_v1c       | Bot        |    0.356 | 0.01  |         nan     |      nan     | 142921 |
| B          | rules_v1c       | BruteForce |    0.998 | 0.01  |         nan     |      nan     |  94197 |
| B          | rules_v1c       | DoS        |    0.994 | 0.01  |         nan     |      nan     | 631049 |
| B          | rules_v1c       | Scan       |    0.053 | 0.01  |         nan     |      nan     |  14374 |
| B          | rules_v1c       | Web        |    0     | 0.01  |         nan     |      nan     |    283 |
| B          | rules_v2        | Bot        |    0.393 | 0.01  |         nan     |      nan     | 142921 |
| B          | rules_v2        | BruteForce |    0.998 | 0.01  |         nan     |      nan     |  94197 |
| B          | rules_v2        | DoS        |    0.993 | 0.01  |         nan     |      nan     | 631049 |
| B          | rules_v2        | Scan       |    0.052 | 0.01  |         nan     |      nan     |  14374 |
| B          | rules_v2        | Web        |    0     | 0.01  |         nan     |      nan     |    283 |

## 4a. CSE-CIC-IDS2018 scenario B, incident-level recall @ 1% FPR

Incidents per category: Bot 10, BruteForce 1, DoS 33, Scan 2, Web 3

| system          |   Bot |   BruteForce |   DoS |   Scan |   Web |   incident_macro |
|:----------------|------:|-------------:|------:|-------:|------:|-----------------:|
| ae_flow+window  | 0     |        0     | 0.296 |  0.397 | 0.006 |            0.14  |
| fuse4_v2        | 0.04  |        0.998 | 0.851 |  0.39  | 0     |            0.456 |
| fuse_all        | 0.04  |        0.895 | 0.194 |  0.388 | 0     |            0.303 |
| gbm_flow+window | 0.057 |        0.992 | 0.001 |  0     | 0.002 |            0.21  |
| gbm_flow_bal    | 0     |        0     | 0     |  0.204 | 0     |            0.041 |
| rules_v1c       | 0.34  |        0.998 | 0.685 |  0.053 | 0     |            0.415 |
| rules_v2        | 0.369 |        0.998 | 0.684 |  0.051 | 0     |            0.42  |

## 4b. Fairness control — label-free systems on 2018, recall @ 1% FPR

Autoencoders given the same access as the rules (2018 benign only, no labels). Fixed in advance: 'rules transfer better' only if rules_v1c beats both adapted autoencoders.

| system                                     |   Bot |   BruteForce |   DoS |   Scan |   Web |   macro |   fpr@1% |
|:-------------------------------------------|------:|-------------:|------:|-------:|------:|--------:|---------:|
| ae_2017_as_evaluated                       | 0     |        0     | 0.001 |  0.399 | 0.007 |   0.081 |     0.01 |
| ae_retrained_2018                          | 0.196 |        1     | 0.996 |  0.965 | 0.859 |   0.803 |     0.01 |
| ae_scaler_refit_2018                       | 0     |        0     | 0.003 |  0.278 | 0     |   0.056 |     0.01 |
| rules_v1c_grounded_2017                    | 0     |        0.032 | 0.035 |  0     | 0     |   0.013 |     0.01 |
| rules_v2_grounded_2017                     | 0     |        0.032 | 0.035 |  0     | 0     |   0.013 |     0.01 |
| rules_v1c (grounded on 2018, from table 4) | 0.356 |        0.998 | 0.994 |  0.053 | 0     |   0.48  |     0.01 |
| rules_v2 (grounded on 2018, from table 4)  | 0.393 |        0.998 | 0.993 |  0.052 | 0     |   0.487 |     0.01 |
