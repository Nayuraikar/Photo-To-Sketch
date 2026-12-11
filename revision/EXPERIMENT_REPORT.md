# Experiment report

## Completed

- Source/repository/data audit, checkpoint hashes, archive CRC checks, and review of saved results.
- Both checkpoints load against the source architecture. `best_modelA.pt` contains G_A and G_B; `best_modelB.pt` contains G_B. Each instantiated generator has 11,388,028 parameters.
- Full 250-image FFHQ evaluation rerun under the exact saved `skip_denoise=True` configuration. Per-image metrics and visual report are under `reproduction/`. Raw/full-PEP legacy central-crop Canny SSIM 0.5088/0.7912. Cycle SSIM/PSNR/MAE 0.8620/27.00/8.95.
- Reproduced 188-reference FFHQ forward FID/KID 194.635/0.167413 and reverse 194.286/0.167734, close to saved 194.681/0.167493 and 194.289/0.167768.
- Paired CUFS PEP ablation over 188 matched photo/sketch IDs, ten configurations; zero failures. Includes per-image Sobel/Canny, source-referenced metrics, paired-sketch SSIM/PSNR/MAE and LPIPS; all leave-one-stage-out variants are present.
- Paired statistical tests and Holm correction across ablation contrasts, with bootstrap CIs and 50,000-draw sign-flip permutations. These do not test raw EPI versus standard CycleGAN.
- Inception FID/KID on raw/full/no-photo-reference CUFS outputs against paired real sketches at n=188 and a deterministic matched n=18 subset. FID numerical warnings noted.
- Same-feature FID numerical cross-check using an equivalent low-rank sample-space SVD on all three CUFS variants at n=188 and matched n=18; the alternative form agrees with the covariance eigendecomposition within 0.000082 FID units.
- LPIPS-AlexNet on all 188 paired CUFS examples for raw/full/no-photo-reference configurations; audit confirmed 564 unique image/configuration rows and exact agreement between per-image and summary means/SDs.
- Robustness test on a seed-42 subset of 25 FFHQ inputs, clean plus eight transformations; 0 failures. Transformed inputs and generated outputs preserved.
- Metric-ranked visual grid, example panels and edge maps.
- CPU-only performance benchmark on tested macOS arm64 host.
- Syntax and file-integrity checks documented in `TEST_AND_VALIDATION_STATUS.md`.
- Six revision regression tests passed, covering checkpoint loading, preprocessing, model dimensions, PEP, paired IDs, metrics and statistical helper behavior.

## Key results

- Raw EPI vs standard CycleGAN legacy score difference +0.0158 remains **not statistically testable** from assets: paired standard CycleGAN per-image values are absent. No p-value is reported.
- Full PEP on paired CUFS: grayscale SSIM vs sketch 0.6045 raw to 0.5733 full; LPIPS 0.1913 to 0.3095; Canny SSIM vs source photo 0.6395 to 0.8681. No-guided/no-LAB configuration gives SSIM 0.6218, LPIPS 0.2338, source Canny 0.7306.
- CUFS Inception FID/KID (raw/full/no-guided/no-LAB): 56.67/0.03031, 156.14/0.17661, 112.93/0.11279 at n=188. FID at matched n=18 is 105.22/191.25/146.37. These are not matched to the baseline outputs.
- Robustness: source Canny SSIM fell 8.03% and 60.89% relative to clean under Gaussian noise SD 10 and 25; it changed by −3.42%, −0.30%, −0.25%, −2.61%, +1.83%, and +1.55% under low light, JPEG 30, JPEG 60, blur, brightness, and contrast respectively. All conditions had n=25 and zero inference failures.
- CPU performance: two separate 50-call blocks measured G_A 5.03 FPS and full PEP 4.57 FPS; an earlier 20-call evaluation-script timing on the same nominal host reported 2.79/2.73 FPS, and the reason for the difference is unknown. Historical JSON and terminal values (35.18/8.42 and 38.19/9.34 FPS) lack hardware metadata. Timing variability is disclosed.

## Failed/blocked work

- Resumed audit found the LPIPS results were already complete, and confirmed their per-image and aggregate consistency. No LPIPS inference was repeated.
- Resumed audit found only the proposed EPI checkpoints in the repository. The standard CycleGAN per-image baseline and checkpoint are absent, so the requested +0.0158 paired significance test remains blocked; no estimates were substituted.
- A targeted same-feature FID low-rank SVD cross-check was added because the original FID calculations emitted floating-point warnings. It agrees within 0.000082, while warning and package-independence limitations remain.
- The performance discrepancy is documented by source and timing context: purpose-built repeated run, earlier 20-iteration evaluator run, historical terminal output, and historical JSON. The reason for the large differences cannot be recovered from the saved metadata.

- One initial CUFS ablation run failed due to a revision-runner CSV field mismatch. That failed log is retained. The corrected run completed all 188 pairs with no failures.
- FID computations emitted overflow/invalid-operation warnings despite finite outputs. An alternate low-rank sample-space SVD calculation using the same features agrees to <0.000082 FID units, but it is not a separate feature-extraction package and does not eliminate the warning/implementation limitation.
- Standard CycleGAN and ControlNet checkpoints/output samples are absent, preventing fair reruns and the paired EPI significance test.
- Semantic face segmentation, MediaPipe landmarks, InsightFace identity, author/ethics documentation, data licensing, and the original manuscript were unavailable.
- No non-portrait generalization experiment was run.
