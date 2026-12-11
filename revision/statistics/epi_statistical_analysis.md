# EPI statistical analysis status

The requested +0.0158 contrast is the difference between reported means 0.5088 (EPI raw output) and 0.4930 (standard CycleGAN). It is a numerical aggregate difference only.

`results/final_eval.csv` has per-image EPI raw photo-referenced Canny EdgeSSIM values for 250 FFHQ photos. No matching standard CycleGAN per-image values or checkpoint/output set is present. The EPI summary in `results_final_metrics_with_baselines.json` does not identify the per-image sample list and the CSV's FFHQ rows cannot be assumed to be the same comparison that generated the 0.4930 mean. Consequently, matching by filename and paired differences cannot be reconstructed.

Paired Wilcoxon signed-rank, permutation test, paired bootstrap confidence interval, effect size, and multiplicity correction were not run. No p-value or confidence interval is available. The difference must not be described as statistically significant. Required next input: standard CycleGAN per-image output/metrics on the exact same test photos and with identical preprocessing and metric code.
