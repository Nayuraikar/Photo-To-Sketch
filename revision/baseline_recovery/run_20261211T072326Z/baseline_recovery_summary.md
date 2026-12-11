# Baseline recovery summary

## Conclusion

NOT TESTABLE: per-image paired baseline/protocol evidence was not recovered. The reported descriptive difference is approximately +0.0158 (raw EPI 0.5088 − Standard CycleGAN 0.4930). It cannot legitimately be called statistically significant from aggregate means alone. No per-image observations, p-values, confidence intervals, or significance claims were fabricated.

## Aggregate baseline evidence

- `cyclegan_edgessim_masked` = 0.4930320584689126 (source `/Users/nayana/Desktop/projects/Photo-To-Sketch/results/results_final_metrics_with_baselines.json`)
- `cyclegan_fwd_fid` = 171.1469551008537 (source `/Users/nayana/Desktop/projects/Photo-To-Sketch/results/results_final_metrics_with_baselines.json`)
- `cyclegan_fwd_kid` = 0.09830133616924286 (source `/Users/nayana/Desktop/projects/Photo-To-Sketch/results/results_final_metrics_with_baselines.json`)
- `cyclegan_fps_pipeline` = 38.0708830998488 (source `/Users/nayana/Desktop/projects/Photo-To-Sketch/results/results_final_metrics_with_baselines.json`)
- `cyclegan_params_m` = 11.378179 (source `/Users/nayana/Desktop/projects/Photo-To-Sketch/results/results_final_metrics_with_baselines.json`)

The JSON records n_reference_sketches=18 and split metadata where available. The generated-image count, exact test IDs, and baseline preprocessing are not established by these aggregate fields.

## EPI per-image evidence

- Source: `/Users/nayana/Desktop/projects/Photo-To-Sketch/results/final_eval.csv`; ID column `file`; raw EdgeSSIM column `sketch_raw_edge_ssim_masked`.
- n=250 unique IDs; duplicate IDs=0; mean=0.5088180111.
- IDs: `['ffhq_0000.png', 'ffhq_0001.png', 'ffhq_0002.png']` … `['ffhq_0247.png', 'ffhq_0248.png', 'ffhq_0249.png']`. Full-PEP metric `sketch_pep_edge_ssim_masked` is separate and not used.
- Legacy metric is Canny-map SSIM on a fixed crop, not semantic face segmentation.

## Pairing audit

{
  "baseline_per_image_values": false,
  "same_original_inputs": false,
  "one_to_one_ids": false,
  "same_metric_implementation": false,
  "same_preprocessing_resolution": false,
  "same_subset_and_direction": false
}

Baseline per-image status: No per-image Standard CycleGAN observations with recoverable IDs found.
Checkpoint status: Blocked: no genuine Standard CycleGAN checkpoint found. Required: baseline 9-block checkpoint, exact architecture/source and state-dict mapping, preprocessing/resolution, metric implementation, and original test IDs/configuration. Do not retrain.
Notebook files inspected: none.
Notebook source/output audit: `/Users/nayana/Desktop/projects/Photo-To-Sketch/revision/baseline_recovery/run_20261211T072326Z/notebook_audit.txt`.

## Missing evidence

The project has no Standard CycleGAN checkpoint or indexed per-image baseline result in the searched roots. Previous named notebooks were absent in this environment, so Cell 11 source/output could not be independently inspected. To continue, provide the genuine baseline checkpoint plus exact architecture/preprocessing/test IDs, or indexed baseline outputs and protocol evidence. Do not retrain for this recovery task.

## Run outputs

`baseline_evidence_inventory.csv`, `epi_per_image_observations.csv`, `notebook_audit.txt`, `reproducibility_log.json`.