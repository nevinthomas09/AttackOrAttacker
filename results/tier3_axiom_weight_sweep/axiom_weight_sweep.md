# Axiom-weight sensitivity (host-disjoint, incident-level, 1% FPR)

                   system  incident_macro   std    fpr  minus_augmentation seeds_above_augmentation
LTN, weight 1 (fixed in advance)           0.353 0.018 0.0111              -0.092                      0/5
            LTN, weight 5           0.443 0.050 0.0118              -0.002                      3/5
           LTN, weight 10           0.440 0.036 0.0116              -0.005                      2/5
rule-derived augmentation           0.445 0.060 0.0118                 NaN                      NaN

Per category:

            LTN, weight 1 (fixed in advance)  LTN, weight 5  LTN, weight 10  rule-derived augmentation
unit                                                                                           
Bot                             0.011          0.042           0.050                      0.024
BruteForce                      0.573          0.775           0.691                      0.914
DoS                             0.580          0.714           0.664                      0.657
Scan                            0.596          0.681           0.739                      0.601
Web                             0.003          0.004           0.054                      0.029