# Edge metric implementation audit

## Findings

- `src/edge_priors.py` uses three model input priors: normalized Sobel gradient magnitude, normalized absolute Laplacian, and Canny (thresholds 100/200).
- `src/evaluation.py`'s evaluation EdgeSSIM converts to grayscale, computes Canny binary maps at 100/200, then computes SSIM with `data_range=255`.
- `src/ablate_structural.py` uses the same Canny map for its photo-referenced EdgeSSIM. Its `edge_ssim_face_masked(..., margin_frac=0.10)` ignores that argument and instead crops 15% from left/right and 10% from top/bottom. `src/evaluation.py` separately hard-codes the same crop.
- `diagnostics/structural_fidelity.py` and `diagnostics/tune_clahe_structural.py` also compute Canny-map SSIM. The former accepts an optional `face_box`, but its normal evaluation call omits it and falls back to a central crop; the latter has a `margin_frac` parameter but hard-codes the crop. Other tuning scripts independently implement the same general Canny comparison.
- This is a central-crop diagnostic, not face segmentation and not semantic face masking.
- Other diagnostic scripts contain independent definitions; they must be checked before combining their numbers. A code search found at least these separate evaluation implementations.

## Manuscript implications

The description “Sobel gradient-magnitude EdgeSSIM with a face-masked region” is unsupported by the primary evaluation implementation. The supported legacy label is **Canny-edge-map SSIM on a central crop**. The saved `edgessim_masked` values are not a genuine face-mask result. No suitable face segmentation mask pipeline or model asset is present. This environment also lacks OpenCV and scikit-image, so the requested same-image metric comparison and visualizations were not run. Do not substitute reported values under the new metric names.

## Definitions for the revised analysis

1. Sobel-magnitude EdgeSSIM: normalize Sobel gradient magnitude consistently, then compute SSIM; specify scaling and range.
2. Canny-edge SSIM: binary Canny maps at a documented threshold, SSIM with fixed range 255.
3. Central-crop Canny SSIM: legacy crop above, explicitly named crop; not semantic segmentation.
4. Face-region metric: unavailable until a validated segmentation method/model is selected and run. Face landmarks alone do not define a reliable facial-area mask.

`edge_metric_comparison.csv` contains newly computed Canny-map and normalized Sobel-magnitude SSIM values for the same 188 paired CUFS images, separately against source photos and paired sketches, across ten PEP configurations. `edge_metric_visualizations/canny_and_sobel_comparison.png` contains objective metric-ranked examples. No semantic face-region metric was computed because no validated segmentation mask pipeline was available.
