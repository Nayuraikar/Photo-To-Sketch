# FID/KID analysis

## Previously reported comparison

The saved 18-reference JSON reports proposed FID 228.24 and KID 0.16675; standard CycleGAN 171.15 / 0.09830; and ControlNet + Stable Diffusion 1.5 168.84 / 0.12008. Lower is preferred, so those saved results favor both named baselines. The baselines could not be rerun because their checkpoints/output files are absent. Do not claim proposed distribution-level superiority.

## Reproduction on the 188-reference setup

Using the saved run configuration, current evaluation code, 250 FFHQ inputs and 188 CUFS references, we reproduced forward FID/KID 194.635 / 0.167413 (saved 194.681 / 0.167493) and reverse 194.286 / 0.167734 (saved 194.289 / 0.167768). The per-image and summary CSVs are in `../reproduction/`. The current metric code emitted floating-point overflow/invalid-operation warnings during covariance/kernel calculations even though the final outputs were finite and close to the saved summary. Treat this as a numerical implementation limitation and revalidate with a vetted FID/KID package before publication.

## Paired CUFS PEP distribution experiment

On generated outputs for 188 filename-ID-matched CUFS photos, compared with the corresponding set of 188 real sketches, FID/KID were:

| Generated configuration | FID, n=188 | KID, n=188 (SD across 50 subsets of 100) | FID, matched n=18 | KID, n=18 (SD across 50 full-size subsets) |
|---|---:|---:|---:|---:|
| Raw generator | 56.67 | 0.03031 (0.00242) | 105.22 | 0.03374 (~0) |
| No guided filter + no LAB histogram matching | 112.93 | 0.11279 (0.00368) | 146.37 | 0.10027 (~0) |
| Full PEP | 156.14 | 0.17661 (0.00613) | 191.25 | 0.17846 (~0) |

These new CUFS results show that full PEP makes outputs more similar to the source-photo structure metric but less similar to the CUFS sketch distribution by these Inception metrics. FID changes substantially between 188 and 18 matched cases (for example full PEP 156.14 to 191.25), illustrating small-sample sensitivity. KID standard deviation at n=18 is near zero because each subset contains the full set; this is not evidence of low population uncertainty.

The generated set here consists of translations of CUFS photos and is not the same generated set as the 250 FFHQ translation benchmark. The 18-sample values are a deterministic matched CUFS subset, not the original manuscript's unidentified 18-reference experiment. They cannot be used to algebraically reconcile its 228.24 FID. Sample IDs, seeds, preprocessing and feature extractor are in `cufs_fid_kid_manifest.json`.

The revision runner used ImageNet Inception V3 with 299x299 resize/ImageNet normalization, KID's cubic polynomial kernel, 50 KID subsets, and a positive-semidefinite covariance eigendecomposition with negative eigenvalues clipped to zero. A targeted numerical check extracted Inception features from the saved generated images and references with the same model and preprocessing, then evaluated the covariance term two ways on those identical arrays: PSD eigendecomposition and an equivalent low-rank sample-space singular-value decomposition. The two formulations agreed within 0.000082 FID units across all six variant/reference-count combinations (n=188 and matched n=18); values are in `fid_stability_validation.csv`. Both formulations emitted floating-point warnings in this environment, so the cross-check confirms close arithmetic agreement but is not an independent feature-extractor/package validation. No human realism judgment was conducted. The reference count of 188 remains modest for high-dimensional FID.
