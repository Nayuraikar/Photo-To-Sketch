# Novelty and positioning

## Defensible contribution

- **Architecture:** a ResNet-9 CycleGAN generator that concatenates three hand-crafted edge-prior channels at both input and decoder output. The underlying residual generator and CycleGAN framework are established designs; novelty is limited to this particular integration unless training ablations establish a new effect.
- **Edge-prior integration:** Sobel magnitude, absolute Laplacian, and Canny maps are deterministic input features. Their combination and double injection may be an application-specific design choice, but the saved evidence does not establish that the combination is novel or that each prior contributes independently.
- **Post-processing:** seven classical image-processing stages form a fixed inference pipeline. The methods are established; two stages explicitly reference the source photograph, so improvements on photo-referenced structure metrics are partly expected by construction.
- **Evaluation/engineering:** bidirectional inference, a web app, and a PEP pipeline are engineering contributions. They are not by themselves methodological novelty.

## Position against named comparison methods

Standard CycleGAN supplies the unpaired image-translation baseline; a fair comparison needs the same train/test data, capacity/training budget, output resolution and evaluation code. ControlNet with Stable Diffusion is a materially different pretrained conditional generation approach and must use identical test IDs/resolution/reference metrics. The local repo lacks either baseline's checkpoint/output data, so saved aggregate comparisons are not independently verifiable.

No new literature claims are made here. Literature numbers embedded in local JSON include different dataset splits or the reverse sketch-to-photo direction and cannot support matched superiority claims.

## Claims to retain or weaken

Defensible wording: “The method injects handcrafted edge priors into a CycleGAN-style generator and applies a source-guided post-processing pipeline. Existing reported results indicate greater similarity to source-photo edge structure, while reported FID/KID are worse than the named baselines.” Do not claim universal sketch-quality or realism superiority, semantic face masking, statistical significance, or independently validated landmark/identity preservation without the missing controlled experiments.

## Limitations

No verified baseline rerun, missing per-image baseline pairs, 18-sample FID set, inconsistent FID artifacts, unavailable manuscript, unverified CUFS provenance/pairing, source-referenced post-processing, no semantic face mask, and missing execution environment currently prevent strong general conclusions.
