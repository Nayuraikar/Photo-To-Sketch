# Response to reviewers — author verification required

We thank the reviewers and editor for their careful feedback. The responses below reflect completed local analyses. The original manuscript source was not in the repository, so section labels refer to the replacement draft and must be mapped to the complete manuscript before resubmission.

## Reviewer 1

**Reviewer comment:** The methodological novelty appears limited.

**Response:** We agree that CycleGAN, ResNet blocks, Sobel/Laplacian/Canny operators, and the classical post-processing stages are established components. We now characterize the work as an application-specific integration: three fixed edge-prior channels are concatenated at both the generator input and output head, followed by a source-guided PEP pipeline. The existing experiments do not isolate training contributions of each edge prior. We have weakened claims of architectural novelty and universal superiority.

**Changes made in the manuscript:** Introduction and contributions; see `manuscript/REVISED_MANUSCRIPT_DRAFT.md` and `novelty/novelty_and_positioning.md`.

**Reviewer comment:** The baseline comparisons may not be fair.

**Response:** We audited the available files. The repository contains no standard CycleGAN checkpoint/per-image outputs or ControlNet outputs. The saved aggregates do not provide complete sample IDs and preprocessing manifests. Accordingly, we did not claim to rerun either baseline and did not substitute another model. The reported FID values are preserved explicitly: EPI 228.24, CycleGAN 171.15, ControlNet 168.84 on the saved 18-reference comparison. The proposed system is worse on this reported FID comparison. A controlled rerun remains contingent on obtaining the exact baseline assets and run manifests.

**Changes made in the manuscript:** Baseline comparison and limitations; details in `reproduction/BASELINE_FAIRNESS_AUDIT.md`.

**Reviewer comment:** EdgeSSIM is over-relied upon; sketch realism needs independent validation.

**Response:** Source inspection found that the legacy EdgeSSIM is SSIM over Canny binary maps at thresholds 100/200. Its “masked” implementation is a hard-coded central crop, not face segmentation. We separately computed Canny-map and normalized Sobel-magnitude SSIM on all 188 paired CUFS cases, against both source photos and paired sketches, and added LPIPS-AlexNet. Raw versus full PEP had paired-sketch grayscale SSIM 0.6045 versus 0.5733 and LPIPS 0.1913 versus 0.3095; source-photo Canny SSIM was 0.6395 versus 0.8681. These results distinguish source correspondence from sketch similarity and do not establish human-perceived realism. No semantic face mask or human rating study was available.

**Changes made in the manuscript:** Metric definitions, PEP ablation, discussion and limitations. The computed metrics and figures are in `ablation/` and `metrics/`.

**Reviewer comment:** FID/KID results contradict structural improvements. Does the method improve sketch quality or mainly resemble the source photograph?

**Response:** The saved baseline comparison has worse EPI FID/KID than both named approaches. We reproduced the 188-reference FFHQ summary at forward FID/KID 194.635/0.167413, close to saved 194.681/0.167493. On paired CUFS-generated sets, raw/full/no-guided-no-LAB outputs had FID 56.67/156.14/112.93 and KID 0.03031/0.17661/0.11279 against the 188 real sketches. At matched n=18, FID was 105.22/191.25/146.37. These outputs/reference sets differ from the original unidentified 18-reference comparison, so they do not reconcile its 228.24 value. Same-feature low-rank SVD recalculation agreed with the covariance eigendecomposition within 0.000082 FID units across the six CUFS cases, although both calculations emitted floating-point warnings and this is not an independent package validation. The paired CUFS ablation is consistent with full PEP increasing source-structure correspondence while decreasing similarity to sketch references by several metrics. The available evidence does not establish human-rated sketch realism or universal superiority.

**Changes made in the manuscript:** Abstract, results, discussion and limitations; new data in `perceptual/fid_kid_analysis.md`.

## Reviewer 3

**Reviewer comment:** Use “near real time” consistently.

**Response:** We use the requested term consistently and qualify it against measured hardware. Two separate 50-call blocks on this macOS arm64 CPU measured G_A at 5.03 FPS (mean 198.99 ms, SD 5.26) and full PEP at 4.57 FPS (mean 218.65 ms, SD 4.38), at 256x256 with five warm-ups per block. An earlier evaluation-script timing on the same nominal host was lower (2.79/2.73 FPS); the reason was not recorded. Historical values also differ (terminal log 38.19/9.34 FPS; aggregate JSON 35.18/8.42 FPS) and lack hardware metadata. We report the measured CPU results without claiming near real time performance.

**Changes made in the manuscript:** Performance section and terminology throughout the draft.

**Reviewer comment:** Define FID, KID, SSIM, PSNR, LPIPS, and LOOCV at first use.

**Response:** The draft expands Fréchet Inception Distance, Kernel Inception Distance, Structural Similarity Index Measure, Peak Signal-to-Noise Ratio, Learned Perceptual Image Patch Similarity, and Leave-One-Out Cross-Validation. Verify first occurrence after inserting this draft into the complete manuscript.

**Changes made in the manuscript:** Evaluation metrics.

**Reviewer comment:** Test whether the EPI EdgeSSIM gain of +0.0158 is statistically significant.

**Response:** The two saved aggregate means are 0.5088 and 0.4930. The EPI 250-image CSV is photo-referenced and does not have paired standard CycleGAN values from the same IDs. We therefore cannot compute the requested paired Wilcoxon/permutation tests, confidence interval, or effect size for this EPI-versus-CycleGAN contrast. We report +0.0158 as numerical only and make no significance claim. Separately, within the 188-pair PEP ablation, full PEP versus raw changed paired-sketch SSIM by −0.03119 (95% paired bootstrap CI −0.03428 to −0.02808; Wilcoxon p=5.586e−30; Holm-adjusted p=3.352e−29), source-photo Canny SSIM by +0.22863 (CI 0.22334 to 0.23403; Wilcoxon p=1.333e−32; Holm p=2.666e−31), and paired-sketch LPIPS by +0.11822 (CI 0.11321 to 0.12344; Wilcoxon p=1.333e−32; Holm p=2.666e−31). Those are PEP effects and do not substitute for the requested EPI baseline test.

**Changes made in the manuscript:** Statistical analysis and PEP ablation; per-image statistics in `statistics/` and `ablation/pep_ablation_stats.csv`.

**Reviewer comment:** Add visual comparisons and representative failure cases.

**Response:** We generated a labelled, metric-ranked grid using paired CUFS examples: source photo, raw output, full PEP, PEP without guided/LAB stages, paired CUFS sketch, and Canny/Sobel maps. Best, median, worst, largest PEP gain/drop, and a source-metric-high/paired-sketch-low case were selected by stated numerical criteria. The grid is `visuals/comparison_grid.png`; selected panels and criteria are indexed in `visuals/visual_results_index.md`. Landmark and identity failures could not be selected because those models/assets were unavailable.

**Changes made in the manuscript:** Failure analysis and visual examples.

**Reviewer comment:** Clarify the experimental methodology and evaluation.

**Response:** We now document the 256x256 resize, edge maps, PEP stages, paired CUFS matching by numeric IDs, separate source/ground-truth metrics, sample counts, robustness conditions, runtime environment, and limitations. All 188 photo/sketch IDs matched; pairing provenance still requires author confirmation.

**Changes made in the manuscript:** Methodology and experimental setup.

## Editor's requirements

**Comment:** Audit data availability, declarations, ethics approval, consent to participate and consent to publish.

**Response:** No original manuscript declarations or supporting ethics/consent records were present. We have not invented approval, a waiver, or participant consent. The replacement draft inserts `[AUTHOR CONFIRMATION REQUIRED]` for ethics, consent to participate, consent to publish, data source/licensing, funding, conflicts, and contributions. It uses the phrase “informed consent” only where the authors must verify documentation. The accessible repository is `Photo-To-Sketch`; the `Photo-To-Sketch-Release` URL was not accessible during audit. The authors must confirm canonical release and ensure the manuscript statement matches submission-system metadata.

**Changes made in the manuscript:** Declarations draft and `manuscript/DECLARATIONS_AUDIT.md`.
