# Visual results index

The grid compares photo, raw generator, full PEP, PEP without the two photo-reference stages, paired CUFS sketch, and Canny maps. Cases were selected by paired metrics, not visual preference:

- best_ground_truth_ssim: CUFS ID 0030; full-PEP ground-truth SSIM 0.6916; source-photo Canny SSIM 0.8820.
- median_ground_truth_ssim: CUFS ID 0079; full-PEP ground-truth SSIM 0.5736; source-photo Canny SSIM 0.8340.
- worst_ground_truth_ssim: CUFS ID 0100; full-PEP ground-truth SSIM 0.4319; source-photo Canny SSIM 0.8746.
- largest_pep_gain: CUFS ID 0178; full-PEP ground-truth SSIM 0.5337; source-photo Canny SSIM 0.9231.
- largest_pep_drop: CUFS ID 0072; full-PEP ground-truth SSIM 0.5129; source-photo Canny SSIM 0.9319.
- source_metric_high_gt_metric_low: CUFS ID 0100; full-PEP ground-truth SSIM 0.4319; source-photo Canny SSIM 0.8746.

The average case is the median full-PEP SSIM. Landmark/identity failures cannot be selected because those models/assets were unavailable. These examples are objective metric-ranked cases, not a human realism study.
