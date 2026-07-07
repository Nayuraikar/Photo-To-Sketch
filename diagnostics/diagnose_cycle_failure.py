"""
Diagnoses why one specific photo's Photo->Sketch->Photo cycle produced an outlier
score. Saves every intermediate stage as a labeled panel so you can see visually
where it breaks, plus prints brightness/contrast stats at each hop.

Usage:
  python diagnose_cycle_failure.py --photo ../samples/testA/f1-006-01.jpg \
                                    --checkpoint ../checkpoints/best_model.pt
"""
import argparse
import cv2
import numpy as np
import torch

from models import load_generators
from inference import load_rgb, photo_to_sketch, to_tensor, tensor_to_rgb
from edge_priors import compute_edge_priors
from pep_pipeline import apply_pep


def label_image(img_rgb, text):
    bar = np.full((28, img_rgb.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(bar, text, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img_rgb])


def stats(name, img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(float)
    print(f"  {name:22s} mean={gray.mean():6.1f}  std={gray.std():6.1f}  "
          f"min={gray.min():5.0f}  max={gray.max():5.0f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photo", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    parser.add_argument("--output", default="../samples/diagnose_failure.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, netG_B = load_generators(args.checkpoint, device=device)

    original_rgb = load_rgb(args.photo)

    print(f"\nDiagnosing: {args.photo}\n")
    stats("Original photo", original_rgb)

    # Forward: Photo -> Sketch
    raw_sketch, pep_sketch = photo_to_sketch(original_rgb, netG_A, device, mode="static")
    stats("Raw sketch (netG_A)", raw_sketch)
    stats("PEP sketch", pep_sketch)

    # Module 4 preprocessing: darken 0.7, then NL-means denoise — done manually here
    # so it can be inspected as its own stage rather than buried inside sketch_to_photo()
    darkened = (pep_sketch.astype(np.float32) * 0.7).clip(0, 255).astype(np.uint8)
    stats("After darken x0.7", darkened)
    denoised = cv2.fastNlMeansDenoisingColored(darkened, None, 10, 10, 7, 21)
    stats("After NL-means denoise", denoised)

    # Reverse: denoised sketch -> netG_B -> PEP
    edges = compute_edge_priors(denoised).unsqueeze(0).to(device)
    denoised_t = to_tensor(denoised, device)
    with torch.no_grad():
        raw_fake_photo = netG_B(denoised_t, edges)
    raw_recon = tensor_to_rgb(raw_fake_photo)
    stats("Raw reconstructed (netG_B)", raw_recon)
    final_recon = apply_pep(raw_recon, pep_sketch, mode="static")
    stats("Final reconstructed photo", final_recon)

    panels = [
        label_image(original_rgb, "Original Photo"),
        label_image(raw_sketch, "Raw Sketch"),
        label_image(pep_sketch, "PEP Sketch"),
        label_image(darkened, "Darkened x0.7"),
        label_image(denoised, "NL-Means Denoised"),
        label_image(raw_recon, "Raw Reconstructed"),
        label_image(final_recon, "Final Reconstructed"),
    ]
    composite = np.hstack(panels)
    cv2.imwrite(args.output, cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    print(f"\nSaved 7-panel breakdown to {args.output}")


if __name__ == "__main__":
    main()