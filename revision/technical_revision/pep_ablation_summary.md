# PEP ablation summary

## Protocol

The revision runner used all 188 filename-ID-matched CUFS photo/sketch pairs. Photos and sketches were RGB-decoded and cubic-resized to 256x256, matching inference preprocessing. One raw G_A output was computed per photo and reused across ten configurations. Per-image outputs and scores are in `pep_ablation_results.csv`; experiment configuration, seed 42, sample IDs, environment and checkpoint hash are in `cufs_pep_ablation_results.manifest.json`. There were zero inference failures in the successful run. The first attempt had a CSV field-schema bug; its failed manifest and CSV are retained with names ending `failed_run` and were not analyzed.

Metrics against the source photograph are separate from metrics against the paired CUFS sketch. The paired LPIPS values use LPIPS 0.1 AlexNet and are recorded in `../perceptual/lpips_per_image.csv`.

## Means across 188 pairs

| Configuration | Grayscale SSIM vs paired sketch | Canny SSIM vs paired sketch | Sobel-magnitude SSIM vs paired sketch | Canny SSIM vs source photo | Sobel-magnitude SSIM vs source photo | LPIPS-Alex vs paired sketch |
|---|---:|---:|---:|---:|---:|---:|
| Raw generator | 0.6045 | 0.4923 | 0.4592 | 0.6395 | 0.6754 | 0.1913 |
| Full PEP | 0.5733 | 0.5248 | 0.3871 | 0.8681 | 0.7982 | 0.3095 |
| PEP without guided filter and LAB histogram matching | 0.6218 | 0.5169 | 0.4763 | 0.7306 | 0.6774 | 0.2338 |

Higher SSIM means greater similarity to the named reference; lower LPIPS is preferred. Full PEP raises source-photo Canny SSIM by 0.2286 (paired 95% bootstrap CI 0.2233 to 0.2340) while reducing paired-sketch grayscale SSIM by 0.0312 (CI −0.0343 to −0.0281) and increasing LPIPS by 0.1182 (CI 0.1132 to 0.1234). Paired Wilcoxon p-values are 1.33e−32 for source Canny SSIM, 5.59e−30 for sketch SSIM, and 1.33e−32 for LPIPS; Holm-adjusted values are in `pep_ablation_stats.csv`. The 50,000-draw sign-flip permutation floor is 2.0e−5 for these effects. Statistical tests quantify these specific paired metric changes, not human judgments of realism.

Removing both source-reference stages improves paired-sketch grayscale SSIM over raw by 0.0173 (95% CI 0.0164 to 0.0183) while source Canny SSIM remains higher by 0.0911 (CI 0.0869 to 0.0954); LPIPS is still worse than raw by 0.0425 (CI 0.0398 to 0.0453). This supports a direct source-guidance effect and shows that other PEP stages can change reference metrics in different directions.

## Interpretation and limits

The metrics disagree by design: source-referenced Canny similarity rewards retained source edges, while paired-sketch SSIM/LPIPS compare against a separate target-domain sketch. The outputs show visible smoothing/tone changes in PEP and metric-ranked distortions in the worst cases. Do not infer improved sketch realism from the photo-referenced gains. Edge metrics use the same resize and definitions across variants; they are distinct from the legacy “masked” central-crop score.

Landmark distance, coverage, and face identity were not computed because the required MediaPipe/InsightFace runtime and model assets were absent. These are not silently skipped samples; their unavailability is recorded in the manifest.


## Reviewer-facing interpretation

The successful ten-configuration CUFS ablation is reused, not rerun. It supports metric-specific stage effects under that protocol. Use paired artist-sketch metrics alongside source-referenced measures; do not call higher source Canny similarity improved realism.
