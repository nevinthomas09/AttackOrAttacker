# Tier 4 verdicts (rules from DECISIONS_TIER4.md)

## R0 reproduction: **REPRODUCED**
| system | level | Tiers 1-3 | this run | equal |
|---|---|---|---|---|
| mlp_ref_category_hd | incident | 0.004 | 0.004 | yes |
| mlp_ltnrules_category_hd | incident | 0.353 | 0.353 | yes |
| mlp_ltnrules_category_hd_w5 | incident | 0.443 | 0.443 | yes |
| mlp_ltnrules_category_hd_w10 | incident | 0.440 | 0.44 | yes |
| mlp_augment_category_hd | incident | 0.445 | 0.445 | yes |
| rules_v1c_category | incident | 0.258 | 0.258 | yes |
| gbm_flow_category_bal_hd | incident | 0.269 | 0.269 | yes |
| gbm_flow+window_category_hd | flow | 0.197 | 0.197 | yes |

## H8 (weight 5): **no detectable difference**
mlp_ltnrules_category_hd_w5 0.443 vs mlp_augment_category_hd_w5 0.403; mean paired difference +0.040; mlp_ltnrules_category_hd_w5 higher in 4/5 seeds; FPR 0.0118 / 0.0117

## H8 (weight 10): **logic better**
mlp_ltnrules_category_hd_w10 0.440 vs mlp_augment_category_hd_w10 0.376; mean paired difference +0.064; mlp_ltnrules_category_hd_w10 higher in 5/5 seeds; FPR 0.0116 / 0.0115

## H9 (mlp_ltnrules_category_hd): **benign rule points needed**
mlp_ltnrules_category_hd_nb 0.286 vs mlp_ltnrules_category_hd 0.353; mean paired difference -0.066; mlp_ltnrules_category_hd_nb higher in 1/5 seeds; FPR 0.0148 / 0.0111

## H9 (mlp_augment_category_hd): **robust (no detectable difference)**
mlp_augment_category_hd_nb 0.494 vs mlp_augment_category_hd 0.445; mean paired difference +0.049; mlp_augment_category_hd_nb higher in 5/5 seeds; FPR 0.0147 / 0.0118

## H10 (rule-derived data in GBM-flow+window): **NOT supported**
primary metric (incident macro, host-disjoint): gbm_flow+window_category_hd_rules 0.095 vs gbm_flow+window_category_hd 0.223; mean paired gain -0.128; positive in 0/5 seeds; category drops >0.05: {'BruteForce': 0.5, 'DoS': 0.174, 'Web': 0.255}; FPR 0.0099 / 0.0127

## F6: paired differences in incident recall (bootstrap over incidents, B=10,000; report only)
`distinguishable` = the 95% interval excludes 0. Per-incident recall is the mean over seeds, so the
interval reflects incident sampling only, not training variation.

                                a                           b  incidents  mean_diff  ci95_lo  ci95_hi  distinguishable  a_better  b_better  within_0.01
         mlp_ltnrules_category_hd          rules_v1c_category         18      0.040   -0.069    0.177            False         7         5            6
         mlp_ltnrules_category_hd         mlp_ref_category_hd         18      0.322    0.155    0.501             True        10         2            6
         mlp_ltnrules_category_hd    gbm_flow_category_bal_hd         18      0.040   -0.221    0.313            False         7         8            3
      mlp_ltnrules_category_hd_w5          rules_v1c_category         18      0.123    0.013    0.256             True        11         3            4
      mlp_ltnrules_category_hd_w5         mlp_ref_category_hd         18      0.405    0.221    0.592             True        15         0            3
      mlp_ltnrules_category_hd_w5    gbm_flow_category_bal_hd         18      0.122   -0.142    0.396            False         8         8            2
     mlp_ltnrules_category_hd_w10          rules_v1c_category         18      0.120    0.021    0.251             True        12         2            4
     mlp_ltnrules_category_hd_w10         mlp_ref_category_hd         18      0.402    0.226    0.588             True        17         0            1
     mlp_ltnrules_category_hd_w10    gbm_flow_category_bal_hd         18      0.119   -0.156    0.398            False        10         8            0
          mlp_augment_category_hd          rules_v1c_category         18      0.108   -0.027    0.267            False        12         3            3
          mlp_augment_category_hd         mlp_ref_category_hd         18      0.390    0.204    0.584             True        14         1            3
          mlp_augment_category_hd    gbm_flow_category_bal_hd         18      0.107   -0.152    0.377            False         9         8            1
       mlp_augment_category_hd_w5          rules_v1c_category         18      0.091   -0.029    0.231            False         9         4            5
       mlp_augment_category_hd_w5         mlp_ref_category_hd         18      0.373    0.199    0.553             True        14         0            4
       mlp_augment_category_hd_w5    gbm_flow_category_bal_hd         18      0.090   -0.175    0.367            False         7         8            3
      mlp_augment_category_hd_w10          rules_v1c_category         18      0.057   -0.091    0.219            False        10         3            5
      mlp_augment_category_hd_w10         mlp_ref_category_hd         18      0.340    0.166    0.527             True        12         0            6
      mlp_augment_category_hd_w10    gbm_flow_category_bal_hd         18      0.057   -0.200    0.330            False         7         8            3
      mlp_ltnrules_category_hd_nb          rules_v1c_category         18     -0.004   -0.203    0.182            False        11         7            0
      mlp_ltnrules_category_hd_nb         mlp_ref_category_hd         18      0.279    0.155    0.411             True        16         0            2
      mlp_ltnrules_category_hd_nb    gbm_flow_category_bal_hd         18     -0.004   -0.197    0.193            False         8         8            2
       mlp_augment_category_hd_nb          rules_v1c_category         18      0.186   -0.040    0.399            False        14         4            0
       mlp_augment_category_hd_nb         mlp_ref_category_hd         18      0.468    0.290    0.649             True        18         0            0
       mlp_augment_category_hd_nb    gbm_flow_category_bal_hd         18      0.185   -0.067    0.446            False        12         6            0
         mlp_ltnrules_category_hd     mlp_augment_category_hd         18     -0.068   -0.166    0.015            False         2        12            4
      mlp_ltnrules_category_hd_w5  mlp_augment_category_hd_w5         18      0.032   -0.013    0.077            False         8         2            8
     mlp_ltnrules_category_hd_w10 mlp_augment_category_hd_w10         18      0.062   -0.004    0.145            False        12         3            3
gbm_flow+window_category_hd_rules gbm_flow+window_category_hd         18     -0.102   -0.287    0.067            False         7        10            1
gbm_flow+window_category_hd_rules          rules_v1c_category         18     -0.193   -0.349   -0.058             True         3         7            8

## F7: nominal 0.1% FPR operating point (report only)
                           system  macro_recall@1%  macro_recall@0.1%  achieved_fpr@0.1%_mean  achieved_fpr@0.1%_max
              mlp_ref_category_hd            0.004              0.001                  0.0019                 0.0082
               rules_v1c_category            0.331              0.250                  0.0010                 0.0011
         gbm_flow_category_bal_hd            0.277              0.088                  0.0018                 0.0079
      gbm_flow+window_category_hd            0.197              0.027                  0.0024                 0.0100
gbm_flow+window_category_hd_rules            0.118              0.081                  0.0015                 0.0030
         mlp_ltnrules_category_hd            0.406              0.361                  0.0019                 0.0065
      mlp_ltnrules_category_hd_w5            0.481              0.398                  0.0024                 0.0099
     mlp_ltnrules_category_hd_w10            0.486              0.415                  0.0018                 0.0039
          mlp_augment_category_hd            0.480              0.452                  0.0024                 0.0100
       mlp_augment_category_hd_w5            0.428              0.372                  0.0020                 0.0045
      mlp_augment_category_hd_w10            0.394              0.326                  0.0020                 0.0066
      mlp_ltnrules_category_hd_nb            0.323              0.179                  0.0029                 0.0205
       mlp_augment_category_hd_nb            0.524              0.441                  0.0036                 0.0263
