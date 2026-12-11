# Manuscript-ready technical discussion drafts

## Contribution and novelty
We integrate three handcrafted edge-prior channels into a bidirectional CycleGAN-style system and evaluate a seven-stage source-guided enhancement pipeline. The generator, CycleGAN objective, edge operators and enhancement algorithms are established techniques; our contribution is their task-specific integration and evaluation. The present evidence does not isolate the effect of each prior through controlled training ablations.

## Baseline comparison
The stored aggregate report gives raw EPI EdgeSSIM 0.5088 and Standard CycleGAN 0.4930, a descriptive difference of 0.0158. Because no Standard CycleGAN checkpoint, indexed per-image results, or complete matching protocol is available, this difference is not a paired statistical result and should not support a significance or definitive superiority claim.

## Independent metrics and FID/KID
On 188 paired CUFS examples, raw generator output achieved paired-sketch grayscale SSIM 0.6045 and LPIPS-Alex 0.1913, while full PEP achieved 0.5733 and 0.3095. Source Canny SSIM rose from 0.6395 to 0.8681, illustrating that source-structure preservation and sketch-reference similarity can move in opposite directions. In the separate 188-reference CUFS distribution experiment, raw versus full PEP FID/KID were 56.67/0.03031 and 156.14/0.17661. These values are protocol-specific and not interchangeable with FFHQ results or the manuscript's unidentified 18-reference baseline comparison.

## EPI significance
Raw EPI mean legacy EdgeSSIM was 0.508818 for 250 FFHQ IDs, versus stored baseline aggregate 0.493032. The aggregate difference (+0.015786) is descriptive only; missing baseline per-image scores and IDs prevent a legitimate paired test. No inferential significance is claimed.

## Ablation and sketch realism
The ten-configuration CUFS ablation shows that full PEP raises photo-referenced Canny SSIM by 0.2286 but lowers paired-sketch grayscale SSIM by 0.0312 and increases LPIPS by 0.1182 relative to raw output. These measures reflect different targets; source-referenced filtering is not evidence of artist-style realism. Metric-ranked visual examples include best, median, worst and largest PEP gain/drop cases, but no blinded human rating was conducted.

## Failure cases and performance
Metric-ranked failure examples demonstrate divergence between source-edge agreement and paired-sketch quality, including poor and enhancement-sensitive cases. Local CPU timing yielded 5.03 FPS for generator inference and 4.57 FPS for the full PEP pipeline at 256×256, with 5 warmups and 100 timed calls. Historical and baseline measurements have incompatible or unknown hardware, so no speedup is claimed; the CPU result does not justify “real time”.

## Robustness and limitations
A seeded 25-portrait study evaluated clean inputs and eight perturbation conditions. High Gaussian noise produced the largest measured change; output SSIM against clean output is stability, not sketch realism. Our validation is portrait-domain only (FFHQ/CUFS-named data); it does not establish arbitrary-photo generalization, comprehensive demographic/pose/occlusion robustness, or independent identity preservation. CUFS pairing provenance and the final manuscript terminology audit require author verification.
