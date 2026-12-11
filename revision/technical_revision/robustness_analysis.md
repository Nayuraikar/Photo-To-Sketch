# Robustness analysis

## Protocol

We selected 25 of the 250 FFHQ test images using a deterministic seed (42) and evaluated the raw generator on clean inputs and eight perturbations. All transformed input copies and output images are saved in `transformed/` and `generated/`; the selected IDs, transform settings, checkpoint hash and runtime are in `robustness_manifest.json`. This is a seeded 25-image study, not a full-set estimate. No baseline models were available for comparison.

Transformations: independent Gaussian noise with pixel standard deviation 10 and 25; low light via gamma 1.7; JPEG quality 30 and 60; brightness multiplier 1.2; contrast multiplier 1.2 about per-image channel means; Gaussian blur 5x5, sigma 1.0. The same samples and transforms were used throughout.

## Findings

All 25 clean and perturbed inputs produced outputs (observed failure rate 0%). Compared with clean output, mean output SSIM was 0.905 for noise SD 10, 0.752 for noise SD 25, 0.884 for low light, 0.920 for JPEG quality 30, 0.957 for JPEG quality 60, 0.976 for increased brightness, 0.979 for increased contrast, and 0.935 for blur. The model is most sensitive to the tested high-noise condition.

Photo-referenced Canny SSIM changed from 0.534 clean to 0.491 (−0.043) under noise SD 10 and 0.209 (−0.325) under noise SD 25. Changes were smaller for JPEG quality 30 (−0.002), quality 60 (−0.001), low light (−0.018), and blur (−0.014). Brightness and contrast perturbations slightly increased the source-referenced score (+0.010 and +0.008); this does not mean those outputs are more realistic.

| Condition | n | Source Canny SSIM | Absolute change vs clean | Relative change vs clean | Output SSIM vs clean | Failure rate |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 25 | 0.534300 | 0.000000 | 0.00% | 1.000000 | 0% |
| Gaussian noise SD 10 | 25 | 0.491377 | −0.042923 | −8.03% | 0.904796 | 0% |
| Gaussian noise SD 25 | 25 | 0.208991 | −0.325309 | −60.89% | 0.752364 | 0% |
| Low light, gamma 1.7 | 25 | 0.516033 | −0.018267 | −3.42% | 0.883945 | 0% |
| JPEG quality 30 | 25 | 0.532691 | −0.001609 | −0.30% | 0.920319 | 0% |
| JPEG quality 60 | 25 | 0.532980 | −0.001320 | −0.25% | 0.956929 | 0% |
| Brightness ×1.2 | 25 | 0.544072 | +0.009772 | +1.83% | 0.976255 | 0% |
| Contrast ×1.2 | 25 | 0.542607 | +0.008307 | +1.55% | 0.978782 | 0% |
| Gaussian blur 5×5, σ=1 | 25 | 0.520330 | −0.013970 | −2.61% | 0.934523 | 0% |

Relative change is computed as the absolute change divided by the clean mean source Canny SSIM (0.534300). The row-level data are in `robustness_summary.csv`; relative changes for Sobel are included there as well.

Landmark and identity consistency could not be measured because the required models/assets were unavailable. Output SSIM versus the clean generated output is a stability measure, not a sketch-quality measure. Results apply only to the stated transforms and 25 selected FFHQ portraits; they do not establish general robustness.


The nine conditions are existing 25-image raw-generator evaluations and are reused. They quantify output stability/source-edge response for selected portrait perturbations; they do not establish generated sketch realism robustness.
