# Tier 3 verdicts (rules from DECISIONS_TIER3.md)

## H6 (GBM-flow): **Data-quantity interpretation supported**
incident macro: size-matched 0.304 vs host-disjoint 0.269; difference +0.035; size-matched higher in 3/5 seeds; FPR 0.0119 / 0.0133

            size-matched  host-disjoint
unit                                   
Bot                0.309          0.612
BruteForce         0.001          0.500
DoS                0.745          0.215
Scan               0.197          0.017
Web                0.266          0.000

## H6 (reference MLP): **Shortcut interpretation supported**
incident macro: size-matched 0.303 vs host-disjoint 0.004; difference +0.299; size-matched higher in 5/5 seeds; FPR 0.0117 / 0.0120

            size-matched  host-disjoint
unit                                   
Bot                0.030          0.019
BruteForce         0.700          0.001
DoS                0.331          0.000
Scan               0.002          0.000
Web                0.451          0.000

### Training attack flows per fold (mean over seeds)
setting     host_disjoint   matched  standard
heldout                                      
Bot              193526.0  193526.0  197766.0
BruteForce         4758.0    4758.0  193429.0
DoS                4758.0    4758.0   10854.0
Scan                438.0     438.0  192903.0
Web                4758.0    4758.0  198212.0

## H7: **Augmentation better**
incident macro (host-disjoint): LTN 0.353 vs augmentation 0.445; difference -0.092; LTN higher in 0/5 seeds; LTN category drops >0.05 vs augmentation: {'BruteForce': 0.341, 'DoS': 0.077}; FPR 0.0111 / 0.0118

            LTN (rule axioms)  augmentation (no logic)  rules alone
unit                                                               
Bot                     0.011                    0.024        0.000
BruteForce              0.573                    0.914        0.000
DoS                     0.580                    0.657        0.655
Scan                    0.596                    0.601        0.634
Web                     0.003                    0.029        0.000
rules alone (incident macro): 0.258

Augmentation vs reference MLP (H1 criteria, reported only): SUPPORTED — primary metric (incident macro, host-disjoint): mlp_augment_category_hd 0.445 vs mlp_ref_category_hd 0.004; mean paired gain +0.441; positive in 5/5 seeds; category drops >0.05: none; FPR 0.0118 / 0.0120

## F2: size-balanced host split — achieved test-benign FPR per seed
                      system  seed 7  seed 13  seed 42  seed 101  seed 2024  macro recall
   gbm_flow_category_bal_hbb  0.0086   0.0006   0.0059    0.0121     0.0003         0.287
gbm_flow+window_category_hbb  0.0248   0.0026   0.0070    0.0175     0.0241         0.712
 ae_flow+window_category_hbb  0.0323   0.0027   0.0065    0.0134     0.0169         0.665
                fuse_all_hbb  0.0277   0.0026   0.0061    0.0148     0.0223         0.745

## F3: CORAL sanity — identity check PASSES (H5 stands)
                    check category  max_feature_change  max_score_change  recall_ref  recall_identity  fpr_ref  fpr_identity passes  distinct_scores_benign_cal  distinct_scores_heldout  share_benign_cal_at_threshold  share_heldout_at_threshold  heldout_score_median  benign_score_median
       (a) identity CORAL      Bot        4.768372e-07          0.933429    0.047726         0.047726 0.010003      0.009963   True                         NaN                      NaN                            NaN                         NaN                   NaN                  NaN
(b) diagnostics reference      Bot                 NaN               NaN         NaN              NaN      NaN           NaN    NaN                     96398.0                    118.0                   8.439744e-07                         0.0              0.000011             0.000011
    (b) diagnostics coral      Bot                 NaN               NaN         NaN              NaN      NaN           NaN    NaN                     88970.0                    139.0                   4.219872e-06                         0.0              0.000024             0.000011

## F5: GBM-flow Bot recall — standard 0.350 | only Bot hosts' benign removed 0.057 | host-disjoint 0.616

## F4: pooled incident-level recall with bootstrap intervals over incidents
                       system  incidents  pooled_incident_recall           ci95
          mlp_ref_category_hd         18                   0.005 [0.002, 0.010]
     mlp_ltnrules_category_hd         18                   0.328 [0.165, 0.501]
      mlp_augment_category_hd         18                   0.396 [0.208, 0.588]
           rules_v1c_category         18                   0.288 [0.111, 0.484]
     gbm_flow_category_bal_hd         18                   0.288 [0.151, 0.430]
gbm_flow_category_bal_matched         18                   0.370 [0.257, 0.501]
   ae_flow+window_category_hd         18                   0.733 [0.525, 0.894]
