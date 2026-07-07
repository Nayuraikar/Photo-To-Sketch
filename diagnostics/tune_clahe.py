"""
Tests several CLAHE configurations (clip limit + tile grid size) on top of the
otherwise-clean pipeline (bilateral + guided_filter + poisson_blend + gamma, i.e.
"PEP minus 3 bad stages"), to find a setting that keeps punchy contrast/dark hair
without reproducing the tile-boundary split artifact.

Usage:
  python tune_clahe.py --photo ../samples/testA/f-007-01.jpg --checkpoint ../checkpoints/best_model.pt
"""
import argparse
import cv2
import numpy as np
import torch

from models import load_generators
from inference import load_rgb, to_tensor, tensor_to_rgb
from edge_priors import compute_edge_priors
from pep_pipeline import (
    stage_bilateral, stage_guided_filter, stage_poisson_blend, stage_gamma_tone_map,
    stage_clahe, MODE_PRESETS,
)


def label_image(img_rgb, text):
    bar = np.full((30, img_rgb.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(bar, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img_rgb])


def apply_variant(raw_sketch_rgb, source_photo_rgb, clip_limit, tile_grid):
    p = MODE_PRESETS["static"]
    img = stage_bilateral(img=raw_sketch_rgb.copy(), d=p["bilateral_d"],
                           sigma_color=p["bilateral_sigma_color"], sigma_space=p["bilateral_sigma_space"])
    img = stage_guided_filter(img, source_photo_rgb, p["guided_radius"], p["guided_eps"])
    if clip_limit is not None:
        img = stage_clahe(img, clip_limit, tile_grid)
    pre_sharpen = img.copy()
    img = stage_poisson_blend(pre_sharpen, pre_sharpen)  # no unsharp in this test, blend is a no-op pass-through
    img = stage_gamma_tone_map(img, p["gamma"])
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photo", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    parser.add_argument("--output", default="../samples/clahe_sweep.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, _ = load_generators(args.checkpoint, device=device)

    photo_rgb = load_rgb(args.photo)
    edges = compute_edge_priors(photo_rgb).unsqueeze(0).to(device)
    photo_t = to_tensor(photo_rgb, device)
    with torch.no_grad():
        raw_fake = netG_A(photo_t, edges)
    raw_sketch_rgb = tensor_to_rgb(raw_fake)

    configs = [
        ("No CLAHE", None, None),
        ("clip=2.2 tile=8x8 (original)", 2.2, (8, 8)),
        ("clip=1.2 tile=8x8", 1.2, (8, 8)),
        ("clip=2.2 tile=4x4", 2.2, (4, 4)),
        ("clip=2.2 tile=16x16", 2.2, (16, 16)),
        ("clip=1.5 tile=16x16", 1.5, (16, 16)),
    ]

    panels = [label_image(photo_rgb, "Input Photo"), label_image(raw_sketch_rgb, "Raw GAN")]
    for label, clip, tile in configs:
        result = apply_variant(raw_sketch_rgb, photo_rgb, clip, tile)
        panels.append(label_image(result, label))

    composite = np.hstack(panels)
    cv2.imwrite(args.output, cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    print(f"Saved sweep to {args.output}")


if __name__ == "__main__":
    main()
