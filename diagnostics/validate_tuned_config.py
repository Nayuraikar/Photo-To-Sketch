"""
Re-runs the final tuned PEP config found by tune_full_pep.py against a separate,
larger test split — to check whether the +0.0378 SSIM margin over raw GAN found
on the original 10-pair set generalizes, or was overfit to those specific faces.

Tuned config (from tune_full_pep.py output):
  bilateral: d=9, sigma_color=100, sigma_space=25
  guided_filter: radius=4, eps=325.12 (i.e. 5e-3 * 255^2)
  hist_alpha=0.0 (off), clahe=off, unsharp=0.0 (off)

Usage:
  python validate_tuned_config.py --test-photos ../samples/test_split_A \
                                   --test-sketches ../samples/test_split_B \
                                   --checkpoint ../checkpoints/best_model.pt
"""
import argparse
import numpy as np
import torch

from models import load_generators
from inference import load_rgb, photo_to_sketch, to_tensor, tensor_to_rgb
from edge_priors import compute_edge_priors
from evaluate import build_matched_pairs, compute_ssim
from pep_pipeline import (
    stage_bilateral, stage_guided_filter, stage_poisson_blend, stage_gamma_tone_map,
)

# --- Final tuned config, locked in from tune_full_pep.py ---
BILATERAL = dict(d=9, sigma_color=100, sigma_space=25)
GUIDED = dict(radius=4, eps=5e-3 * (255 ** 2))  # 325.12


def apply_tuned_pep(raw_sketch_rgb, source_photo_rgb):
    img = stage_bilateral(raw_sketch_rgb.copy(), BILATERAL["d"], BILATERAL["sigma_color"], BILATERAL["sigma_space"])
    img = stage_guided_filter(img, source_photo_rgb, GUIDED["radius"], GUIDED["eps"])
    pre_sharpen = img.copy()
    # hist_match, clahe, unsharp all off per tuned config
    img = stage_poisson_blend(img, pre_sharpen)
    img = stage_gamma_tone_map(img, 1.0)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-photos", required=True)
    parser.add_argument("--test-sketches", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, _ = load_generators(args.checkpoint, device=device)

    pairs = build_matched_pairs(args.test_photos, args.test_sketches)
    if not pairs:
        raise SystemExit("No matched pairs found — check folder paths.")

    raw_scores, tuned_scores = [], []

    for photo_file, sketch_file in pairs:
        photo_rgb = load_rgb(f"{args.test_photos}/{photo_file}")
        gt_rgb = load_rgb(f"{args.test_sketches}/{sketch_file}")

        edges = compute_edge_priors(photo_rgb).unsqueeze(0).to(device)
        photo_t = to_tensor(photo_rgb, device)
        with torch.no_grad():
            raw_fake = netG_A(photo_t, edges)
        raw_sketch_rgb = tensor_to_rgb(raw_fake)

        tuned_rgb = apply_tuned_pep(raw_sketch_rgb, photo_rgb)

        raw_ssim = compute_ssim(raw_sketch_rgb, gt_rgb)
        tuned_ssim = compute_ssim(tuned_rgb, gt_rgb)
        raw_scores.append(raw_ssim)
        tuned_scores.append(tuned_ssim)

        print(f"{sketch_file:25s} raw={raw_ssim:.4f}  tuned={tuned_ssim:.4f}  delta={tuned_ssim-raw_ssim:+.4f}")

    raw_mean = np.mean(raw_scores)
    tuned_mean = np.mean(tuned_scores)

    print(f"\nEvaluated {len(pairs)} pairs (larger validation split)")
    print(f"Raw GAN SSIM:        {raw_mean:.4f}")
    print(f"Tuned PEP SSIM:      {tuned_mean:.4f}")
    print(f"Margin:              {tuned_mean - raw_mean:+.4f}")
    print(f"\n(Original 10-pair margin was +0.0378 — compare against that to check generalization.)")


if __name__ == "__main__":
    main()
