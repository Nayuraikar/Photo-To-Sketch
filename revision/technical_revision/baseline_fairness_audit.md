# Baseline fairness audit

## Assets found

The repository contains proposed G_A/G_B checkpoints and aggregate metric JSON/CSV. It contains no identified standard CycleGAN checkpoint, ControlNet/Stable Diffusion model outputs, baseline per-image metric file, or baseline output images for the named controlled comparison. The saved JSON reports standard CycleGAN and ControlNet aggregate values, but does not include sample IDs, full preprocessing, feature extractor version/hash, or per-image outputs.

## Comparability concerns

- Proposed FID 228.2387/KID 0.166752, standard CycleGAN FID 171.1470/KID 0.098301, and ControlNet FID 168.8372/KID 0.120076 are reported in one JSON, with `n_reference_sketches=18`, seed 42, and split metadata 170/18. This does not prove every generated set used exactly identical IDs/resolution/preprocessing.
- Other saved `final_eval_summary.csv` gives FID 194.6810 and KID 0.167493, a material discrepancy with the JSON and no matching run manifest.
- README's proposed model inference resizes to 256x256, but baseline preprocessing cannot be checked from available assets.
- Proposed and baseline EdgeSSIM values use legacy Canny central-crop code per source inspection; no independent rerun validates identical metric implementation across the baselines.
- Only the proposed model weights are present. No same-input generation can be repeated for either named baseline.
- Literature baselines embedded in JSON use different splits, datasets, and sometimes the opposite translation direction. They must not be treated as matched experimental comparisons.

## Conclusion

The stored aggregate figures preserve evidence of what was previously reported, including the worse proposed FID. They do not establish a fair, reproducible baseline comparison. Do not replace missing baseline outputs with unrelated pretrained models. Re-run only after obtaining the exact baseline implementations/checkpoints, matching sample IDs and preprocessing, and storing per-image outputs plus a configuration manifest.
