# Test and validation status

- Python syntax compilation: **passed** for 33 files under `src/`, `diagnostics/`, and `webapp/`; bytecode was written under `/private/tmp`, not into the repository.
- Revision CSV structural validation: an independent follow-up caught one missing field in the EPI significance row and two extra fields in the reproduction comparison. The rows were corrected; all CSVs are revalidated in the final checks below.
- Existing result JSON parsing: **passed** for both aggregate JSON files.
- Existing result preservation: original JSON files remain unchanged; the audit recorded their SHA-256 hashes.
- `git diff --check`: **passed**.
- Checkpoint deserialization: **passed** for both checkpoint files against the source architecture; ZIP CRC checks passed; each generator has 11,388,028 parameters.
- FFHQ inference/evaluation: **passed** for 250 images using saved matched settings, outputs written under `revision/reproduction/`.
- CUFS paired PEP ablation: **passed** for 188 pairs and 10 configurations, zero inference failures. One preceding runner attempt failed at CSV serialization; retained logs show the schema error and the corrected rerun succeeded.
- Revision unit checks: **6 passed** (checkpoint loading/parameter count, preprocessing ranges/shapes, generator output dimensions, full and bypass PEP, metrics and CUFS pairing, paired-statistic helper).
- Paired CUFS LPIPS, FID/KID, edge-metric comparisons, robustness and CPU timing: **executed** and saved under corresponding revision folders. LPIPS audit confirmed 188 unique pairs per configuration and exact summary agreement. FID covariance arithmetic was cross-checked against an equivalent low-rank SVD on the same Inception features: maximum absolute difference 0.0000812 across six cases. Floating-point warnings remain; this is not a package-independent feature-extraction validation.
- Standard CycleGAN/ControlNet runtime tests and paired raw-EPI-vs-CycleGAN significance: **blocked** by missing baseline checkpoints/per-image outputs.
- Semantic face mask, landmarks and identity model checks: **blocked** by absent segmentation/model assets and optional dependencies.
- System Python lacks the optional ML dependencies; the previously created temporary venv was used for runtime work. Full application build: no project build/test configuration was found.
- Final structural validation: **passed** for 20 CSVs and 9 JSON files; no inconsistent CSV row widths or JSON parse errors. All revision PNGs verified as readable; required consolidated/summary plots are present and nonempty. Consolidated comparison grid is 1792×1740 pixels.
- LPIPS source-output audit: **passed**; 564 unique `(ID, configuration)` rows, 188 per each of the three configurations; means and sample SDs agree with the summary CSV within 1e−10.
- FID numerical cross-check: **completed**; six n=188/n=18 comparisons, maximum difference between PSD eigendecomposition and same-feature low-rank SVD 0.0000812 FID units. Both routes emitted warnings in this numerical environment; no independent package-level feature-extractor check was run.
- EPI significance CSV and reproduction comparison CSV schema issues discovered during resumed audit were corrected. The paired EPI-versus-standard-CycleGAN test remains unestimable due missing baseline observations.
- Revision regression suite rerun after the resumed edits: **6 passed** in 0.551 s. One PyTorch `torch.load(weights_only=False)` FutureWarning was emitted for the trusted local checkpoints.
- Final static checks: `compileall` passed for `src/`, all revision scripts, and tests; whitespace scan passed across the audit/reviewer/manuscript documents; `git diff --check` passed. Git status contains only the untracked `revision/` directory, with no tracked original source/result changes.
- Abbreviation/editorial check: FID, KID, SSIM, PSNR, LPIPS, and LOOCV are expanded at first use in the draft; exact phrase “informed consent” appears in declarations; “near real time” is used consistently and no “real-time” spelling remains.
- Visuals: key comparison, perceptual, robustness and EPI plots are readable PNGs and nonempty; comparison grid is 1792×1740. Numerical claims in the resumed edits were checked against underlying CSVs, including LPIPS summaries and FID cross-check values.

Syntax compilation establishes parse validity only; it is not a substitute for runtime tests.
