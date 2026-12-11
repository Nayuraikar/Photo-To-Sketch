# Revision status checklist

Legend: **Done** = completed from available assets; **Partial** = audit/draft only; **Blocked** = experiment requires missing runtime/assets; **Author action** = confirmation/document required.

| Concern/action | Implementation/evidence | Result | Manuscript change | Status |
|---|---|---|---|---|
| Repository inventory, hash, environment | `INITIAL_AUDIT.md` | Commit `6232395…`; Python 3.9.6; core dependencies absent | Audit | Done |
| Load both checkpoints and run full inference | `models.load_generators`; full FFHQ run | Both archives load; each generator 11,388,028 parameters | Verified | Done |
| Reproduce original metrics | `reproduction/reproduction_comparison.csv` | Main FFHQ Canny/cycle metrics and n=188 FID/KID closely reproduced | Reproduction settings and discrepancies disclosed | Done, FID caution |
| EPI architecture/checkpoint parameter verification | Source inspection + successful state load | 11.388M independently counted | Architecture verified | Done |
| Dataset counts/dimensions | standard-library file headers | 250 FFHQ, 188 CUFS photos, 188 sketches | Dataset scope described | Done (provenance pending) |
| Edge metric source and crop semantics | `metrics/edge_metric_audit.md` | Canny SSIM; central crop; no semantic mask | Corrects wording | Done |
| Sobel/Canny/crop/face-mask same-image comparison | `metrics/edge_metric_comparison.csv` over same paired CUFS IDs | Canny and Sobel comparisons run; semantic mask unavailable | Crop correctly distinguished from facial segmentation | Partial |
| Fair CycleGAN/ControlNet comparison | baseline assets absent | Aggregate values preserved, not verified | Worse FID disclosed | Blocked |
| EPI +0.0158 statistical test | paired baseline rows absent; repository search finds only proposed checkpoints | EPI raw values have 250 rows; no exact matched standard CycleGAN per-image values; paired p-value/CI/effect size are not estimable | Numerical-only wording; no significance claim | Blocked (requires standard CycleGAN checkpoint or paired per-image outputs on the exact 250 IDs) |
| PEP leave-one-stage-out and CUFS metrics | 188 paired CUFS photos/sketches; 10 configurations | Results, paired statistics, LPIPS, plot and manifest saved | Circularity and independent sketch metric results added | Done |
| FID/KID and reference sensitivity | FFHQ 250/188 references; CUFS 188 plus matched n=18; same-feature low-rank SVD check | FID values reproduced; alternative covariance calculation agrees within 0.000082; numeric warnings remain | Worsened reported baseline comparison retained; sample/reference domains separated; caveats added | Partial (warnings remain; no package-independent extractor validation) |
| LPIPS sketch validation | Per-image file and script audited | 564 unique rows: 188 matched CUFS IDs × 3 configurations; recomputed means/SDs match summary exactly | Raw/full/no-source-reference paired-sketch LPIPS reported | Done for these 3 configurations |
| Robustness conditions | Seeded 25 FFHQ; clean + eight transforms | 0 inference failures; source Canny relative change ranges from −60.89% (noise SD25) to +1.83% (brightness); each n=25 | Absolute/relative changes and limits added | Done (subset only) |
| Publication visual grid and failures | Objective metric-ranked CUFS cases | Consolidated labelled grid plus representative and failure panels | Visual section added | Done |
| Performance/near real time | CPU macOS arm64; two separate 50-call blocks, 5 warmups each; 20-call evaluation timing retained separately | Repeated benchmark 5.03 FPS generator, 4.57 FPS full PEP; earlier timing 2.79/2.73; historical terminal 38.19/9.34 and JSON 35.18/8.42 have unknown hardware | Timing contexts and unknown discrepancy disclosed; no unsupported near real time claim | Partial (historical metadata unrecoverable) |
| Novelty positioning | source-level assessment | modest combination/engineering contribution | Claims weakened | Partial |
| Manuscript source revision | manuscript absent | Separate draft created | Cannot map full original | Partial |
| Declarations and informed consent | no documentation | placeholders only | Author confirmation required | Author action |
| Repository URL discrepancy | remote URL inspection | first accessible; Release inaccessible | Audit note | Done (canonical release confirmation pending) |
| Tests/final verification | Syntax compilation, CSV/JSON, checkpoint CRC, reproduction and experiment outputs | Static checks passed; inference experiments passed; FID numerical warnings retained | Outcomes documented | Partial |
