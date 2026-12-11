# Initial repository audit

> This file preserves the initial read-only snapshot, taken before a compatible runtime was installed. Its execution/checkpoint statements below describe that point in time. Subsequent successful checkpoint loading, inference, metrics, and tests are recorded in `EXPERIMENT_REPORT.md` and `TEST_AND_VALIDATION_STATUS.md`.

## Scope and snapshot

- Repository: `Photo-To-Sketch`; local `HEAD`: `6232395cfe22b7139a68ecd581f64885b814226c`.
- Working tree was clean at the start of this audit.
- Host: macOS 27.0, arm64; active interpreter: Python 3.9.6.
- No manuscript source or PDF was found in the repository inventory.
- The audit is read-only with respect to all original assets. New revision work is in this directory.

## Repository structure

`src/` contains model, inference, edge-prior, PEP, evaluation, visual identity, and structural ablation modules. `diagnostics/` contains evaluation, tuning, visualization, cycle-consistency, LOOCV, and PEP ablation scripts plus older result CSVs. `checkpoints/` contains two Torch checkpoints. `eval_data/` contains 250 FFHQ images and 188 CUFS-named photos plus 188 CUFS-named sketches. `samples/` contains smaller testA/testB images. `results/` contains aggregate JSON, per-image CSV, a summary CSV, plots, and identity diagnostic images. `webapp/` contains application code and assets. No manuscript source was found.

## Architecture and inference (source inspection)

`src/models.py` defines an EPIResnetGenerator with 3 image input channels plus 3 edge-prior channels at encoder input, a 7x7 stem, two stride-2 downsampling convolutions, nine residual blocks at 256 channels (`ngf=64`), two transposed-convolution upsampling layers, and a 7x7 Tanh output head that concatenates the three edge maps again. It has 3 output channels and expects spatial dimensions compatible with the two down/up stages. Each CycleGAN generator has 11,388,028 parameters by the saved aggregate JSON; the baseline generator is reported as 11,378,179 parameters. Parameter counts have not been independently recomputed because PyTorch is absent.

`src/edge_priors.py` builds normalized Sobel gradient magnitude, normalized absolute Laplacian, and Canny at thresholds 100/200 from RGB-to-gray input. `src/inference.py` resizes every image to 256x256 with cubic interpolation, converts RGB uint8 to `[−1,1]`, builds edge priors from that resized image, runs the selected generator, maps Tanh output to uint8, and applies PEP for photo-to-sketch. Reverse inference darkens and denoises before G_B. Device selection is CUDA when available, otherwise CPU; the code has no explicit MPS selection.

PEP's static pipeline is bilateral filtering, LAB histogram transfer (source photo reference), guided filtering (source photo guide), CLAHE, unsharp masking, Poisson blending, and gamma mapping. The guided filter depends on `cv2.ximgproc` from opencv-contrib-python. PEP parameter comments disclose tuning on an 18-image set and circularity concerns; this is not evidence of independent validation.

## Checkpoints

| File | Size | SHA-256 | Container observation |
|---|---:|---|---|
| `checkpoints/best_modelA.pt` | 91,143,887 bytes | `fcf43034a39b0fd43fc56431df8d176b8467c28fc7cc74ea07636a50b64812aa` | PyTorch zip archive, root `epoch_190` |
| `checkpoints/best_modelB.pt` | 45,573,053 bytes | `d3da54ed1132283fc79d6e4c8ee5f8b06ac3ceb5cb625f67f3c191146acd2377` | PyTorch zip archive, root `supervised_GB_epoch_25` |

The archives are readable as zip containers, but cannot be loaded as PyTorch state dictionaries in this environment. Thus key compatibility, tensor shapes, forward execution, and intended-generator mapping remain **unverified**. The different archive roots/size and B's `supervised_GB_epoch_25` label warrant checking its training provenance before asserting that both checkpoints are the paired CycleGAN generators. Saved metrics assert the model parameter count, but that does not verify checkpoint loading.

## Dataset inventory

| Directory | Count | Dimensions from file headers | Pairing status |
|---|---:|---|---|
| `eval_data/ffhq_test` | 250 PNG | 512x512 | Unpaired portrait set; no ground-truth sketches present |
| `eval_data/cufs_real_photos` | 188 JPEG | 200x250 | Names `cufs_photo_NNNN.jpg` |
| `eval_data/cufs_real_sketches` | 188 JPEG | 200x250 | Names `cufs_sketch_NNNN.jpg`; numeric filename sets match photos exactly |

All 188 numeric IDs match between the CUFS-named photo and sketch folders. Exact SHA-256 checks found no byte-identical duplicates within each folder. Numeric pairing still requires dataset provenance confirmation; perceptual duplicate checks and license research were not run. See `DATASET_REPORT.md`.

## Existing experiment inventory and reported values

`results/results_final_metrics.json` reports: EPI generator 11.388028M parameters; generator-only 35.1788 FPS; full PEP 8.4218 FPS; legacy `edgessim_masked` full PEP 0.791135, raw 0.508818, photo-reference-stage-removed 0.568922; proposed FID 228.2387 and KID 0.166752 (SD 0.01454199) against 18 reference sketches; ControlNet FID 168.8372, KID 0.120076 (SD 0.00940796); split metadata 170/18, seed 42, 20 FPS runs.

`results/results_final_metrics_with_baselines.json` additionally reports standard CycleGAN 11.378179M parameters, 38.0709 FPS, legacy masked EdgeSSIM 0.493032, FID 171.1470, KID 0.098301 (SD 0.015652). It includes literature values with differing datasets/splits/directions; those are not controlled local baseline experiments.

`results/final_eval.csv` has 250 FFHQ rows and per-image EPI outputs, including photo-referenced Canny EdgeSSIM, central-crop values, landmarks and identity fields. `results/final_eval_summary.csv` reports a different FID/KID pair (194.681 / 0.167493 forward). `diagnostics/results/final_eval_summary.csv` reports yet another forward FID/KID (194.716 / 0.167412) and reverse FID/KID (242.319 / 0.254351). These outputs are not one internally consistent experiment. Diagnostic images exist under `results/visual_identity_check/`; a PNG report exists at `results/evaluation_report.png`.

## Code/manuscript and reproducibility inconsistencies

1. No manuscript is present to check against the implementation; all manuscript statements must be treated as unverified.
2. EdgeSSIM in `src/evaluation.py` and `src/ablate_structural.py` is SSIM over Canny binary maps, not Sobel magnitude. The so-called face-masked version crops the central 70% width by 80% height (15% horizontal and 10% vertical margins), not a semantic face mask. `margin_frac` exists in one implementation but is ignored in favor of hard-coded margins. Definitions differ across diagnostics.
3. Photo-referenced similarity metrics compare generated sketches to their source photo and are circularity-sensitive. Guided filtering and LAB histogram matching directly consume that photo.
4. Saved EPI FID/KID are reported against only 18 reference sketches, while other files contain different aggregate scores and a 250-image evaluation. Their evaluation IDs/settings are not attached to every result artifact.
5. The purported baseline metrics do not have their per-image outputs or baseline checkpoints in this repository. ControlNet and standard CycleGAN cannot be rerun from the assets found.
6. Existing evaluation imports optional InsightFace, MediaPipe, torchvision Inception, LPIPS and OpenCV-contrib. `requirements.txt` does not list InsightFace, ONNX Runtime, or MediaPipe, despite evaluation comments requiring them. LPIPS is listed, but its script's weights may require download.
7. Numerous diagnostic commands reference `best_model.pt`, `evaluate.py`, or `build_matched_pairs` in modules that do not exist at those paths; several appear stale or internally inconsistent.
8. No deterministic configuration snapshot, per-image paired baseline output, checkpoint provenance manifest, dataset license, or complete environment lockfile was found.
9. README says CPU-only, while saved FPS has no hardware, device, timer synchronization, warmup, or complete timing protocol in the JSON.

## Environment and executable status

The active Python 3.9.6 environment lacks every core dependency checked: PyTorch, torchvision, OpenCV, NumPy, scikit-image, SciPy, LPIPS, Matplotlib, MediaPipe, and InsightFace. Therefore neither checkpoint loading nor inference/metric scripts can run. This report does not claim successful reproduction. Original scripts were inspected; they were not executed because imports fail before model evaluation.

## Prioritized issues

1. Install a documented compatible environment and successfully load both checkpoints; establish checkpoint provenance and generator mapping.
2. Reproduce inference and save raw per-image outputs/configuration/hashes without touching original files.
3. Correctly define edge metrics (Sobel magnitude, Canny, central crop); do not label a crop as a face mask. A genuine face segmentation model and validated mask are not present.
4. Recover baseline checkpoints/outputs and exact sample IDs, or explicitly limit baseline claims to previously reported, unverified aggregates.
5. Recalculate paired metrics and statistical inference only after both methods have per-image outputs on identical cases.
6. Separate photo-referenced structural preservation from independent sketch realism; rerun reference metrics at documented sample counts.
7. Conduct PEP ablation and robustness experiments with controlled inputs, failure handling and saved configurations.
8. Obtain manuscript, publication metadata and author/institution confirmations for ethics, consent, funding and conflicts.

See `REVISION_STATUS.md` for task-by-task status.

## Follow-up verification

After this snapshot, a temporary Python environment was used to load both checkpoints, run the 250-image FFHQ reproduction and the paired CUFS experiments, and execute the revision tests. Each instantiated generator has 11,388,028 parameters. The unresolved baseline, ethics/provenance, semantic segmentation, and hardware-metadata blockers remain as listed in the current status report. This section is an addendum; the initial environment observations above are retained as historical context.
