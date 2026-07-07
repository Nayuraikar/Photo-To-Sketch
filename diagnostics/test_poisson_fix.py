"""
Tests a corrected stage_poisson_blend that uses a mask with a margin from the
image border (instead of a full-frame mask touching every edge), which should
eliminate the blotchy gradient-drift artifact visible in the disclosure-default
pipeline's Poisson blend stage.

Usage:
  python test_poisson_fix.py --photo ../samples/testA/f-007-01.jpg --checkpoint ../checkpoints/best_model.pt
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
    stage_clahe, stage_unsharp_mask, stage_gamma_tone_map, MODE_PRESETS,
)


def stage_poisson_blend_fixed(sharpened_rgb, base_rgb, margin=15):
    """Same gradient-domain blend, but with a mask that has a margin from the
    image border, giving seamlessClone a defined boundary to blend against."""
    h, w = base_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[margin:h - margin, margin:w - margin] = 255
    center = (w // 2, h // 2)
    src_bgr = cv2.cvtColor(sharpened_rgb, cv2.COLOR_RGB2BGR)
    dst_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
    blended_bgr = cv2.seamlessClone(src_bgr, dst_bgr, mask, center, cv2.MIXED_CLONE)
    return cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB)


def label(img, text):
    bar = np.full((26, img.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(bar, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photo", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    parser.add_argument("--output", default="../samples/poisson_fix_compare.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, _ = load_generators(args.checkpoint, device=device)
    photo_rgb = load_rgb(args.photo)
    edges = compute_edge_priors(photo_rgb).unsqueeze(0).to(device)
    photo_t = to_tensor(photo_rgb, device)
    with torch.no_grad():
        raw_fake = netG_A(photo_t, edges)
    raw_rgb = tensor_to_rgb(raw_fake)

    p = MODE_PRESETS["static"]
    img = stage_bilateral(raw_rgb.copy(), p["bilateral_d"], p["bilateral_sigma_color"], p["bilateral_sigma_space"])
    img = stage_lab_histogram_match(img, photo_rgb, alpha=p["hist_match_alpha"])
    img = stage_guided_filter(img, photo_rgb, p["guided_radius"], p["guided_eps"])
    img = stage_clahe(img, p["clahe_clip"], p["clahe_tile"])
    pre_sharpen = img.copy()
    img = stage_unsharp_mask(img, p["unsharp_strength"])

    # OLD (buggy full-frame mask) vs NEW (margin mask), same input
    from pep_pipeline import stage_poisson_blend as old_poisson
    old_blend = old_poisson(img.copy(), pre_sharpen)
    new_blend = stage_poisson_blend_fixed(img.copy(), pre_sharpen)

    old_final = stage_gamma_tone_map(old_blend, p["gamma"])
    new_final = stage_gamma_tone_map(new_blend, p["gamma"])

    panels = [
        label(photo_rgb, "Input"),
        label(pre_sharpen, "Pre-sharpen (base)"),
        label(img, "Sharpened (unsharp out)"),
        label(old_blend, "OLD poisson (full-frame mask)"),
        label(old_final, "OLD final"),
        label(new_blend, "NEW poisson (margin mask)"),
        label(new_final, "NEW final"),
    ]
    composite = np.hstack(panels)
    cv2.imwrite(args.output, cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    print(f"Saved comparison to {args.output}")
    print("Check specifically: does the blotchy discoloration on the cheek/face disappear in NEW final vs OLD final?")


if __name__ == "__main__":
    main()
