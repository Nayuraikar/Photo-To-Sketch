# Reference-set audit

- Local CUFS-named directories have 188 photos and 188 sketches, each 200x250. Numeric IDs match 0000–0187. Pair provenance is not documented locally.
- Saved `results_final_metrics.json` reports 18 held-out reference sketches (split metadata 170/18, seed 42), but does not save the 18 IDs. Proposed FID/KID are 228.24 / 0.16675.
- Saved final evaluation terminal log uses 188 references and 250 generated FFHQ outputs; it reports forward FID/KID 194.681 / 0.16749. This was reproduced as 194.635 / 0.16741.
- The revision CUFS ablation FID/KID experiment uses generated outputs for 188 matched CUFS photos and the paired 188 sketches. A deterministic seed-42 matched subset of 18 was separately computed from exactly those features. It is not the original unidentified 18-reference comparison.
- Inception V3 features use torchvision ImageNet weights, 299x299 bilinear resize and ImageNet normalization. Output preprocessing and sample IDs are recorded in the manifests.
- FID changes materially for the matched n=18 versus n=188 CUFS experiment. The old evaluation implementation emitted numeric warnings; the PSD formulation also emitted floating-point warnings but finite outputs. A low-rank sample-space SVD recalculation, using the same freshly extracted feature arrays as the PSD calculation, agreed within 0.000082 FID units across the six CUFS comparisons. This verifies close arithmetic agreement, but not an independent package/feature-extractor implementation; retain numerical caution.
- The FFHQ and CUFS generated sample sets, reference counts and domains differ; do not combine them into a single table as if they were matched experiments.
