# Revised manuscript draft — author verification required

> This draft is not submission-ready because the original manuscript source was not found. It incorporates the new executable analyses described in the revision folder. Restore the complete source manuscript, verify all author confirmations, and independently validate the FID implementation before submission.

## Title

Edge Preserving Bidirectional Photo to Sketch Synthesis with Deep Learning Based CycleGAN

## Abstract (replacement draft)

We evaluate a bidirectional CycleGAN-style ResNet generator with edge-prior integration (EPI), conditioned on Sobel, Laplacian, and Canny edge priors, and a seven-stage source-guided post-enhancement processing (PEP) pipeline. Checkpoint loading and 256x256 CPU inference were verified. On 250 FFHQ portraits, legacy Canny-edge Structural Similarity Index Measure (SSIM) against the source photo was 0.5088 for raw output and 0.7912 after PEP; this implementation's “masked” score is a central crop, not a facial segmentation mask. On 188 paired CUFS cases, full PEP increased source-photo Canny SSIM by 0.2286 (95% paired bootstrap confidence interval (CI) 0.2233–0.2340), while grayscale SSIM against paired sketches decreased by 0.0312 (CI −0.0343 to −0.0281) and Learned Perceptual Image Patch Similarity (LPIPS) increased by 0.1182 (CI 0.1132–0.1234). Against 188 CUFS reference sketches, raw and full-PEP outputs had Fréchet Inception Distance (FID) of 56.67 and 156.14 and Kernel Inception Distance (KID) of 0.03031 and 0.17661, respectively. The saved 18-reference baseline comparison also reports worse EPI FID (228.24) than standard CycleGAN (171.15) and ControlNet with Stable Diffusion 1.5 (168.84); those baseline outputs were unavailable for rerun. The evidence supports a trade-off between source-structure correspondence and sketch-domain similarity, not universal superiority. The reported raw EPI versus standard CycleGAN EdgeSSIM difference of +0.0158 remains untested for paired statistical significance because per-image baseline results are missing.

## Introduction and contributions

Photo-to-sketch translation is an image-to-image translation problem in which structural correspondence and sketch-domain appearance are distinct objectives. We investigate a CycleGAN-style generator with three deterministic edge priors concatenated at the encoder input and decoder output, together with a fixed source-guided post-processing pipeline. The contribution is an application-specific integration and evaluation, not a new CycleGAN objective or a new family of edge operators. The manuscript should characterize the design as an engineering/methodological combination and avoid claims of universal sketch realism.

The revised contribution claims should be limited to: (i) implementation of a bidirectional ResNet CycleGAN with three injected edge maps; (ii) an explicit classical post-processing pipeline; and (iii) analysis of the tension between source-referenced structure metrics and target-domain distribution metrics. Claims that each edge prior independently improves quality require a controlled training ablation, which is not available here.

## Methodology

The source code defines a ResNet-9 generator with 3 RGB channels and 3 edge-prior channels at the first layer, nine residual blocks at 256 channels, and edge-prior concatenation at the output head. Both checkpoints loaded against this architecture; the instantiated generators each have 11,388,028 parameters. Input images are cubic-resized to 256x256 and normalized to [−1,1]. Edge priors are grayscale Sobel gradient magnitude and absolute Laplacian normalized by their image maxima, plus Canny edges at thresholds 100 and 200.

The static photo-to-sketch post-processing pipeline applies bilateral filtering, LAB histogram matching, guided filtering, contrast-limited adaptive histogram equalization (CLAHE), unsharp masking, Poisson blending, and gamma mapping. LAB matching and guided filtering explicitly use the source photograph. Metrics comparing the resulting image to the photograph are therefore source-referenced and cannot establish realism against artist-produced sketches.

## Evaluation methodology and metric definitions

Fréchet Inception Distance (FID) and Kernel Inception Distance (KID) compare feature distributions (lower is generally preferred). Structural Similarity Index Measure (SSIM) and Peak Signal-to-Noise Ratio (PSNR) are full-reference image similarity measures (higher is generally preferred). Learned Perceptual Image Patch Similarity (LPIPS) and mean absolute error (MAE) are distances (lower is generally preferred). Leave-One-Out Cross-Validation (LOOCV) refers to fitting/evaluating a configuration while leaving out each observation in turn; no new LOOCV analysis was run. Metric interpretation depends on the reference image/domain.

The legacy EdgeSSIM is SSIM computed over binary Canny maps at thresholds 100 and 200. The “masked” implementation uses a fixed central crop (15% horizontal and 10% vertical margins), not a semantic face mask. The CUFS ablation separately computes Canny-map SSIM and per-image normalized Sobel gradient-magnitude SSIM against both source photos and paired sketches. A validated semantic facial-region metric was not computed; do not describe the crop as face segmentation.

## Results and interpretation

Saved aggregate results report raw EPI EdgeSSIM 0.5088 and standard CycleGAN 0.4930, a numerical difference of +0.0158. Per-image standard CycleGAN values are unavailable, so the requested paired Wilcoxon test, permutation test, confidence interval, and effect size for this EPI comparison cannot be calculated and no significance claim is made. The 250-image rerun reproduced raw and full-PEP central-crop Canny SSIM as 0.5088 and 0.7912. These compare to source photos and directly respond to the source-guided PEP stages.

The saved 18-reference FID/KID comparison reports 228.24 / 0.16675 for EPI, 171.15 / 0.09830 for CycleGAN, and 168.84 / 0.12008 for ControlNet. These favor the named baselines on FID. The 188-reference FFHQ evaluation was reproduced at FID/KID 194.635 / 0.16741 forward. On paired CUFS photo inputs, raw/full/no-source-reference PEP gave FID 56.67/156.14/112.93 and KID 0.03031/0.17661/0.11279 against the paired real-sketch set. These are different generated sets from the 18-reference comparison and cannot establish baseline ranking. Matched 18-sample FID estimates (105.22/191.25/146.37 for the three CUFS variants) show sample-count sensitivity. A low-rank sample-space SVD recalculation on the same Inception features agreed with the covariance eigendecomposition within 0.000082 FID units across these six CUFS comparisons; both approaches emitted floating-point warnings in the tested numerical environment, so this arithmetic cross-check does not establish package-independent validation. The estimates remain limited by small reference counts and feature-domain mismatch.

## Ablation, perceptual validation, and robustness

On 188 paired CUFS cases, full PEP changed paired-sketch grayscale SSIM from 0.6045 (raw) to 0.5733 and LPIPS from 0.1913 to 0.3095, while source Canny SSIM rose from 0.6395 to 0.8681. Removing guided filtering and LAB matching yielded paired-sketch SSIM 0.6218, LPIPS 0.2338, and source Canny SSIM 0.7306. The paired differences are statistically strong after Holm adjustment across tested configurations, but describe metric changes, not a human realism study. Leave-one-stage-out data are in `ablation/pep_ablation_results.csv`. A seeded 25-image FFHQ stress test found zero inference failures; output SSIM versus clean was 0.752 under Gaussian noise SD 25 and 0.920/0.957 for JPEG quality 30/60. Landmark and identity robustness were unavailable. The visual grid uses objective metric-ranked cases: the best and median paired-sketch SSIM examples are IDs 0030 and 0079; ID 0100 is the worst paired-sketch SSIM and has high source-referenced but low target-referenced scores; ID 0072 has the largest full-PEP paired-sketch SSIM drop. Visual inspection also shows substantial smoothing of facial strokes in full-PEP outputs, particularly in these low-scoring cases. These examples illustrate both successful and failing behavior and were not selected solely for appearance. The labelled grid and selection criteria are in `visuals/`.

## Performance

The saved JSON reports 35.18 frames per second (FPS) generator-only and 8.42 FPS full pipeline without hardware details. On the tested macOS arm64 CPU, two independent blocks of 50 timed iterations (five warm-ups each) at 256x256 measured G_A at 5.03 FPS (mean 198.99 ms, standard deviation (SD) 5.26 ms) and full PEP at 4.57 FPS (mean 218.65 ms, SD 4.38 ms); file I/O was excluded. An evaluation-script timing run on the same host was lower (2.79/2.73 FPS), so timing should be interpreted cautiously. This host does not support a near real time claim, and results should not be generalized to untested hardware.

## Limitations and conclusion

Current limitations include the missing original manuscript, absent baseline checkpoints/per-image results, an 18-reference legacy FID comparison, numerical warnings in FID computation, source-referenced post-processing metrics, no semantic face mask, no landmark/identity run, no human perceptual study, and unverified dataset provenance/licensing. The conclusion should state that the method combines edge-prior conditioning and source-guided post-processing, with evidence of higher source-structure correspondence but worse reported FID and paired-sketch LPIPS after full PEP than raw outputs. It should not claim universal sketch-quality superiority.

## Declarations (draft only)

Ethical approval: `[AUTHOR CONFIRMATION REQUIRED]`.

Consent to participate: `[AUTHOR CONFIRMATION REQUIRED: confirm whether informed consent was obtained or provide documented dataset/institutional basis.]`

Consent to publish: `[AUTHOR CONFIRMATION REQUIRED: verify permissions for identifiable face images and examples; state informed consent only if documented.]`

Data availability: `[AUTHOR CONFIRMATION REQUIRED: identify canonical repository/release, dataset source/licensing, and asset availability.]`

Funding, competing interests, and author contributions: `[AUTHOR CONFIRMATION REQUIRED]`.
