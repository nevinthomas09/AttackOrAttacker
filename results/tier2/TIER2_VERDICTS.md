# Tier 2 verdicts (rules from DECISIONS_TIER2.md)

## H1 (rule-axiom LTN): **SUPPORTED**
primary metric (incident macro, host-disjoint): mlp_ltnrules_category_hd 0.353 vs mlp_ref_category_hd 0.004; mean paired gain +0.349; positive in 5/5 seeds; category drops >0.05: none; FPR 0.0111 / 0.0120

## H2 (label-axiom hybrid loss): **NOT supported**
primary metric (incident macro, host-disjoint): mlp_ltnlabels_category_hd 0.002 vs mlp_ref_category_hd 0.004; mean paired gain -0.002; positive in 1/5 seeds; category drops >0.05: none; FPR 0.0123 / 0.0120

## H4 / H3-B (label-free baselines, incident macro @ 1% FPR)
                    system  incident_macro    fpr
   ae_flow+window_category           0.805 0.0126
          iforest_category           0.272 0.0101
            ocsvm_category           0.804 0.0125
         hindy_ae_category           0.372 0.0121
ae_flow+window_category_hd           0.807 0.0194
       iforest_category_hd           0.256 0.0105
         ocsvm_category_hd           0.808 0.0175
      hindy_ae_category_hd           0.438 0.0131

## H5 (CORAL): **NOT supported**
scenario-B macro coral 0.000 vs ref 0.209; gain -0.209; positive in 0/5 seeds; FPR {'gbm_fw_coral': 0.0071, 'gbm_fw_ref': 0.01}
