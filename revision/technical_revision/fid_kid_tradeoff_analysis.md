# FID/KID trade-off and protocol audit

## Stored aggregate comparison (18-reference metadata)

| Method | EdgeSSIM | FID ↓ | KID ↓ | Provenance and comparability |
|---|---:|---:|---:|---|
| Proposed, full pipeline | 0.7911 | 228.24 | 0.16675 | `results/results_final_metrics_with_baselines.json`; reported aggregates; no per-image outputs |
| Standard CycleGAN | 0.4930 | 171.15 | 0.09830 | same JSON, but checkpoint and IDs absent |
| ControlNet + SD1.5 | 0.3014 | 168.84 | 0.12008 | same JSON; pretrained/fine-tuned provenance/output set not locally available |

These stored numbers describe a structural-versus-distribution trade-off: proposed EdgeSSIM is higher, while its FID/KID are worse. The aggregate record is insufficient to establish the sets used exactly the same sample IDs, preprocessing, feature extractor, or resolution. Treat as reported comparison, not independently reproduced fair baseline evidence.

## Separately reproduced protocols (do not pool)

The FFHQ-250 outputs with a CUFS-188 reference set yielded FID/KID about 194.635/0.167413 in the reproduced run. A separate CUFS-188 paired-photo generation experiment yielded raw 56.67/0.03031 and full PEP 156.14/0.17661. Its matched seed-42 CUFS n=18 subset yielded raw 105.22/0.03374 and full PEP 191.25/0.17846. Those n=18 values are not the unidentified 18-reference manuscript values. FFHQ and CUFS generated sets, references and domains must remain separate.

FID changes substantially with reference count and uses a high-dimensional Inception feature Gaussian estimate; 18 references are particularly weak evidence. At n=188, the saved implementation emitted floating-point warnings. A same-feature covariance calculation via PSD eigendecomposition and sample-space SVD agreed within 0.000082, which checks arithmetic agreement but not an independent extractor or library. KID n=18 subset variability is effectively zero because the full sample is reused; it does not imply certainty. No new FID/KID calculation was run for this revision.

Plausible explanation: edge preservation rewards alignment with source portrait structure, whereas FID/KID reward similarity to the hand-drawn reference distribution's feature statistics. PEP can preserve/enhance photographic contours and tonal details while retaining photographic texture, smoothing, or stylization unlike the artist sketches. Over-enhancement and limited diversity are hypotheses consistent with results, not separately established causal mechanisms. Feature extractor suitability and small reference sets limit conclusions. Do not reconcile contradictory values without identical generated files, reference IDs and preprocessing.
