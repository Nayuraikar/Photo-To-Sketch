# Diagnostics Scripts

This directory contains various scripts designed to diagnose, evaluate, visualize, and fine-tune the components of the Photo-To-Sketch pipeline, particularly the Post-Enhancement Processing (PEP) stages.

## File Descriptions

### Evaluation & Metrics
- **`check_grayscale_ssim.py`**: Computes and checks SSIM (Structural Similarity Index Measure) specifically for grayscale images.
- **`decompose_ssim.py`**: Breaks down the SSIM metric into its core components (luminance, contrast, and structure) for deeper analysis of image quality.
- **`evaluate_cycle_consistency.py`**: Evaluates cycle consistency metrics (important for cycle-consistent GAN models or when testing forward + reverse pipelines).
- **`evaluate_perceptual.py`**: Evaluates outputs using perceptual metrics such as LPIPS to gauge human-like perceived quality.
- **`evaluate_tuned_perceptual.py`**: A specialized script for evaluating perceptual metrics specifically for tuned configurations.
- **`structural_fidelity.py`**: Dedicated to computing and analyzing the structural fidelity of the generated sketches compared to the source or ground truth.
- **`loocv_validate.py`**: Performs Leave-One-Out Cross-Validation (LOOCV) to robustly validate model configurations or hyperparameter choices.

### Diagnostics & Visualization
- **`compare_visuals.py`**: Visually compares different outputs (e.g., raw GAN output vs. PEP output, or different checkpoints) side-by-side.
- **`diagnose_cycle_failure.py`**: Specifically isolates and diagnoses instances where cycle consistency fails.
- **`diagnose_pep_stage.py`**: Isolates and runs diagnostics on individual stages of the PEP pipeline.
- **`diagnose_pep_stage_visual.py`**: Provides visual diagnostics for individual stages of the PEP pipeline.
- **`test_poisson_fix.py`**: Tests and evaluates fixes or modifications to the Poisson blending stage.
- **`visualize_all_stages.py`**: Renders and visualizes the image as it passes through each consecutive stage of the full pipeline.

### Hyperparameter Tuning & Ablation
- **`ablate_pep.py`**: Runs ablation studies on the Post-Enhancement Processing (PEP) pipeline, disabling certain stages to measure their individual impact.
- **`tune_all_pep_params.py`**: A comprehensive script to tune all parameters within the PEP pipeline simultaneously.
- **`tune_clahe.py`**: Focuses specifically on tuning the parameters for the CLAHE (Contrast Limited Adaptive Histogram Equalization) stage.
- **`tune_clahe_structural.py`**: Tunes CLAHE parameters with a specific focus on maximizing structural fidelity metrics.
- **`tune_fine_grid.py`**: Performs a fine-grained grid search for hyperparameter tuning.
- **`tune_full_pep.py`**: Script for executing a full-scale tuning of the entire PEP pipeline.
- **`tune_pep_params.py`**: A more targeted script for tuning specific PEP parameters.
- **`validate_tuned_config.py`**: Takes a tuned hyperparameter configuration and formally validates it against evaluation metrics.
