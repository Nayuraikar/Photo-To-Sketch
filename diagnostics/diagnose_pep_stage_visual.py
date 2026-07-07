"""
Visual stage-by-stage PEP breakdown — renders each stage's output as an image
panel, so numerical collapse (e.g. the guided_filter eps bug) is visible directly
rather than only in printed stats.

Usage:
  python diagnose_pep_stage_visual.py --photo ../samples/testA/f1-006-01.jpg \
                                       --checkpoint ../checkpoints/best_model.pt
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


def label_image(img_rgb, text):
    bar = np.full((28, img_rgb.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(bar, text, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img_rgb])


def run_pipeline(raw_sketch, photo_rgb, guided_eps):
    p = MODE_PRESETS["static"]
    panels = []

    img = stage_bilateral(raw_sketch.copy(), p["bilateral_d"], p["bilateral_sigma_color"], p["bilateral_sigma_space"])
    panels.append(("1. bilateral", img.copy()))

    img = stage_lab_histogram_match(img, photo_rgb, alpha=p["hist_match_alpha"])
    panels.append(("2. lab_hist_match", img.copy()))

    img = stage_guided_filter(img, photo_rgb, p["guided_radius"], guided_eps)
    panels.append(("3. guided_filter", img.copy()))

    img = stage_clahe(img, p["clahe_clip"], p["clahe_tile"])
    panels.append(("4. clahe", img.copy()))

    pre_sharpen = img.copy()
    img = stage_unsharp_mask(img, p["unsharp_strength"])
    panels.append(("5. unsharp", img.copy()))

    img = stage_poisson_blend(img, pre_sharpen)
    panels.append(("6. poisson_blend", img.copy()))

    img = stage_gamma_tone_map(img, p["gamma"])
    panels.append(("7. gamma (final)", img.copy()))

    return panels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photo", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    parser.add_argument("--output", default="../samples/pep_stage_visual.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, _ = load_generators(args.checkpoint, device=device)

    photo_rgb = load_rgb(args.photo)
    edges = compute_edge_priors(photo_rgb).unsqueeze(0).to(device)
    photo_t = to_tensor(photo_rgb, device)
    with torch.no_grad():
        raw_fake = netG_A(photo_t, edges)
    raw_sketch = tensor_to_rgb(raw_fake)

    # Row 1: original buggy eps=1e-3 (unscaled — reproduces the collapse)
    buggy_panels = run_pipeline(raw_sketch, photo_rgb, guided_eps=1e-3)
    # Row 2: fixed, correctly scaled eps
    fixed_panels = run_pipeline(raw_sketch, photo_rgb, guided_eps=1e-3 * (255 ** 2))

    row1 = np.hstack([label_image(photo_rgb, "Input Photo")] +
                      [label_image(img, f"BUGGY eps=1e-3: {name}") for name, img in buggy_panels])
    row2 = np.hstack([label_image(raw_sketch, "Raw GAN Sketch")] +
                      [label_image(img, f"FIXED eps=65: {name}") for name, img in fixed_panels])

    # pad rows to equal width if needed
    w = max(row1.shape[1], row2.shape[1])
    if row1.shape[1] < w:
        row1 = np.pad(row1, ((0, 0), (0, w - row1.shape[1]), (0, 0)), constant_values=255)
    if row2.shape[1] < w:
        row2 = np.pad(row2, ((0, 0), (0, w - row2.shape[1]), (0, 0)), constant_values=255)

    composite = np.vstack([row1, row2])
    cv2.imwrite(args.output, cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    print(f"Saved comparison to {args.output}")


if __name__ == "__main__":
    main()