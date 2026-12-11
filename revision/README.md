# Research revision workspace

This directory contains the reproducibility audit and reviewer-response material for the major revision. It preserves all pre-existing project results. The original system Python lacked core dependencies; a separate temporary environment was installed and used to run the completed experiments. Saved legacy values are labelled separately from new reproductions. See `INITIAL_AUDIT.md` and `EXPERIMENT_REPORT.md`.

## Contents

- `INITIAL_AUDIT.md`: repository, architecture, checkpoint, data, results, code consistency, and environment findings.
- `DATASET_REPORT.md`: local data counts, dimensions, pairing caveats, and provenance gaps.
- `EXPERIMENT_REPORT.md`, `REVISION_STATUS.md`: completed and blocked tasks.
- `reproduction/`: reproduced FFHQ per-image metrics, summary, visual report, manifest, existing-value comparison, and baseline fairness audit.
- `metrics/`: EdgeSSIM audit, same-image Canny/Sobel comparisons, and edge visualization.
- `statistics/`: EPI-only per-image observations and a blocked baseline significance test; no fabricated paired values.
- `notebooks/01_baseline_evidence_recovery_and_paired_significance.ipynb`: read-only search of prior notebooks/assets, aggregate baseline provenance, EPI raw per-image recovery, and a fail-closed paired significance workflow.
- `baseline_recovery/`: timestamped evidence inventory, summary, EPI observation copy, notebook-output audit, and reproducibility log. The current local audit found no prior baseline notebook, no Standard CycleGAN checkpoint, and no per-image Standard CycleGAN scores; aggregate JSON is preserved separately from paired evidence.
- `ablation/`: 188-pair per-image PEP ablation, paired statistics, generated examples, plots, manifest, and circularity analysis.
- `perceptual/`: reproduced FFHQ summary, CUFS FID/KID at 188 and matched 18 samples, same-feature low-rank FID cross-check, LPIPS per-image data, and plots.
- `robustness/`: transformed inputs/outputs, per-image and summary metrics, manifest, plots, and visual grids for a seeded 25-image subset.
- `performance/`: reproduced CPU timing and historical value comparison.
- `TEST_AND_VALIDATION_STATUS.md`: static checks and blocked runtime tests.
- `novelty/`: defensible contribution positioning.
- `manuscript/`: revision draft, change log, and declarations audit.
- `visuals/`: labelled comparison grid, representative cases, failure cases, and index.

## Execution commands

The following revision-local commands were executed successfully from repository root after dependencies were installed in a separate Python environment:

```bash
PYTHONPATH=src python src/evaluation.py --photos eval_data/ffhq_test --real-sketches-dir eval_data/cufs_real_sketches --real-photos-dir eval_data/cufs_real_photos --checkpoint-a checkpoints/best_modelA.pt --checkpoint-b checkpoints/best_modelB.pt --mode static --recon-input raw --darken-factor 1.0 --skip-denoise --skip-identity --fps-runs 20 --csv revision/reproduction/reproduced_ffhq_matched.csv --report-png revision/reproduction/reproduced_ffhq_matched_report.png
PYTHONPATH=src python revision/scripts/run_cufs_pep_ablation.py
python revision/scripts/summarize_cufs_ablation.py
PYTHONPATH=src python revision/scripts/compute_cufs_fid_kid.py
python revision/scripts/compute_cufs_lpips.py
PYTHONPATH=src:revision/scripts python revision/scripts/validate_cufs_fid_stability.py
PYTHONPATH=src python revision/scripts/run_robustness.py
PYTHONPATH=src:revision/scripts python revision/scripts/benchmark_performance.py
PYTHONPATH=src:revision/scripts python -m unittest discover -s revision/tests -v
```

Use a compatible environment matching `requirements.txt` plus the documented optional metric packages. The project evaluation script defaults to the original `results/` folder; retain the explicit revision-local output flags when rerunning. No run should overwrite original results.

The saved LPIPS evaluation is complete (188 matched photo/sketch IDs for each of three configurations). The EPI-versus-standard-CycleGAN paired significance test remains blocked because no standard CycleGAN checkpoint or matched per-image baseline results exist. The FID values were cross-checked on identically re-extracted features using an equivalent low-rank covariance calculation; numerical warnings remain documented. See the corresponding analysis files before using any values in a manuscript.

The stability check uses saved generated images and references; it does not rerun model inference. Performance runner writes a fresh timing result under `revision/performance/` when explicitly invoked. Before other experiments, establish a Python/PyTorch/OpenCV-contrib environment compatible with this macOS arm64 host and record an environment lock/config. Revision-local runners save per-image outputs, sample IDs, configuration, hashes, logs, and failures. Baseline reruns require exact baseline weights/source and matching inputs.

## Submission readiness

Not ready for submission. The manuscript source is absent; standard CycleGAN/ControlNet outputs and paired per-image EPI baseline data remain missing; semantic face segmentation, landmarks, identity checks, and original hardware metadata remain unavailable. Ethics, informed consent, data licensing, and canonical repository release details require author verification. FID covariance arithmetic cross-checks closely but retains numerical warnings and small-sample limitations. See `REVISION_STATUS.md`.
