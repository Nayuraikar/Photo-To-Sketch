"""
Runs each PEP stage individually on one image and prints brightness stats after
each, to pinpoint exactly which stage collapses the output.

Usage:
  python diagnose_pep_stage.py --photo ../samples/testA/f1-006-01.jpg --checkpoint ../checkpoints/best_model.pt
"""
import argparse
import cv2
import numpy as np
import torch

from models import load_generators
from inference import load_rgb, to_tensor, tensor_to_rgb
from edge_priors import compute_edge_priors
from pep_pipeline import (
    stage_bilateral, stage_lab_histogram_match, stage_guided_filter,
    stage_clahe, stage_unsharp_mask, stage_poisson_blend, stage_gamma_tone_map,
    MODE_PRESETS,
)


def stats(name, img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(float)
    print(f"  {name:28s} mean={gray.mean():6.1f}  std={gray.std():6.1f}  "
          f"min={gray.min():5.0f}  max={gray.max():5.0f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photo", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, _ = load_generators(args.checkpoint, device=device)

    photo_rgb = load_rgb(args.photo)
    edges = compute_edge_priors(photo_rgb).unsqueeze(0).to(device)
    photo_t = to_tensor(photo_rgb, device)
    with torch.no_grad():
        raw_fake = netG_A(photo_t, edges)
    raw_sketch = tensor_to_rgb(raw_fake)

    p = MODE_PRESETS["static"]
    print(f"\nStage-by-stage breakdown: {args.photo}\n")
    stats("0. Raw GAN sketch", raw_sketch)

    img = stage_bilateral(raw_sketch.copy(), p["bilateral_d"], p["bilateral_sigma_color"], p["bilateral_sigma_space"])
    stats("1. + bilateral", img)

    img = stage_lab_histogram_match(img, photo_rgb, alpha=p["hist_match_alpha"])
    stats("2. + lab_hist_match", img)

    img = stage_guided_filter(img, photo_rgb, p["guided_radius"], p["guided_eps"])
    stats("3. + guided_filter", img)

    img = stage_clahe(img, p["clahe_clip"], p["clahe_tile"])
    stats("4. + clahe", img)

    pre_sharpen = img.copy()
    img = stage_unsharp_mask(img, p["unsharp_strength"])
    stats("5. + unsharp", img)

    img = stage_poisson_blend(img, pre_sharpen)
    stats("6. + poisson_blend  <-- suspect", img)

    img = stage_gamma_tone_map(img, p["gamma"])
    stats("7. + gamma (final)", img)


if __name__ == "__main__":
    main()