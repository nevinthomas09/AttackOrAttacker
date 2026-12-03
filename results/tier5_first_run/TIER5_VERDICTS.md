# Tier 5 verdicts (rules from DECISIONS_TIER5.md)

## R0 reproduction (rules v1c grounded on 2018, scenario B): **REPRODUCED**
flow macro 0.480 (Tier 1: 0.48); incident macro 0.415 (Tier 1: 0.415)

## H11 (LTN rule axioms, 2017-grounded): **NOT supported**
incident macro ltn_w1 0.111 vs ref 0.041; mean paired gain +0.070; positive in 4/5 seeds; category drops >0.05: {'BruteForce': 0.199}; FPR 0.0033 / 0.0099

## H12 (rule-derived data, 2017-grounded): **NOT supported**
incident macro aug_w1 0.000 vs ref 0.041; mean paired gain -0.041; positive in 0/5 seeds; category drops >0.05: {'BruteForce': 0.199}; FPR 0.0000 / 0.0099

## H13a (LTN, knowledge re-grounded on 2018 benign): **NOT supported**
incident macro ltn_w1_local 0.089 vs ltn_w1 0.111; mean paired gain -0.021; positive in 1/5 seeds; category drops >0.05: {'DoS': 0.111}; FPR 0.0054 / 0.0033

## H13b (rule-derived data, re-grounded on 2018 benign): **NOT supported**
incident macro aug_w1_local 0.000 vs aug_w1 0.000; mean paired gain +0.000; positive in 0/5 seeds; category drops >0.05: none; FPR 0.0007 / 0.0000

## All systems, 2018 scenario B (mean of seeds)
category        Bot  BruteForce    DoS   Scan  Web  flow_macro  incident_macro  fpr@1%  macro@0.1%  fpr@0.1%
system                                                                                                      
aug_w1        0.000       0.000  0.000  0.000  0.0       0.000           0.000   0.000       0.000     0.000
aug_w1_local  0.000       0.000  0.000  0.000  0.0       0.000           0.000   0.001       0.000     0.000
ltn_w1        0.000       0.000  0.872  0.000  0.0       0.174           0.111   0.003       0.132     0.000
ltn_w1_local  0.000       0.000  0.506  0.003  0.0       0.102           0.089   0.005       0.054     0.000
ltn_w5        0.000       0.000  0.000  0.000  0.0       0.000           0.000   0.000       0.000     0.000
ref           0.000       0.199  0.065  0.000  0.0       0.053           0.041   0.010       0.000     0.001
rules_2018    0.356       0.998  0.994  0.053  0.0       0.480           0.415   0.010       0.398     0.001

## Reported without decision: ltn_w5 vs ref
incident macro ltn_w5 0.000 vs ref 0.041; mean paired gain -0.041; positive in 0/5 seeds; category drops >0.05: {'BruteForce': 0.199}; FPR 0.0000 / 0.0099

## Paired incident-level differences (bootstrap over 2018 incidents within each category, B=10,000; report only)
macro_diff is on the scale of the primary metric. Primary rows are the only ones interpreted. Incidents are treated as exchangeable within a category although several share a source host, so intervals are optimistic.
           a            b  incidents  categories  macro_diff  ci95_lo  ci95_hi  distinguishable  primary
      ltn_w1          ref         49           5       0.070    0.040    0.096             True     True
      aug_w1          ref         49           5      -0.041   -0.042   -0.040             True     True
ltn_w1_local   rules_2018         49           5      -0.326   -0.349   -0.302             True     True
aug_w1_local   rules_2018         49           5      -0.415   -0.447   -0.382             True     True
      ltn_w1   rules_2018         49           5      -0.304   -0.321   -0.288             True    False
      aug_w1   rules_2018         49           5      -0.415   -0.447   -0.382             True    False
      ltn_w5          ref         49           5      -0.041   -0.042   -0.040             True    False
      ltn_w1       aug_w1         49           5       0.111    0.084    0.137             True    False
ltn_w1_local aug_w1_local         49           5       0.089    0.062    0.118             True    False
