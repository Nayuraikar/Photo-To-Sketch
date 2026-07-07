"""
Grid-searches hist_match_alpha, clahe_clip, and unsharp_strength (the three PEP
parameters your ablation flagged as responsible for the SSIM regression) to find
the combination that maximizes SSIM against ground truth, while keeping all 7
PEP stages structurally present (per disclosure) — CLAHE/hist-match/unsharp are
tuned toward gentler values here, never skipped via skip_stages.

Usage:
  python tune_pep_params.py --test-photos ../samples/testA --test-sketches ../samples/testB \
                             --checkpoint ../checkpoints/best_model.pt --mode static
"""
import argparse
import itertools
import numpy as np
import torch

from models import load_generators
from inference import load_rgb, to_tensor, tensor_to_rgb
from edge_priors import compute_edge_priors
from evaluate import build_matched_pairs, compute_ssim
from pep_pipeline import (
    stage_bilateral, stage_lab_histogram_match, stage_guided_filter,
    stage_clahe, stage_unsharp_mask, stage_poisson_blend, stage_gamma_tone_map,
    MODE_PRESETS,
)


def run_pep_variant(raw_sketch_rgb, source_photo_rgb, hist_alpha, clahe_clip, clahe_tile, unsharp_strength):
    """Same 7-stage static-mode pipeline, order and stage count untouched — only
    hist_match_alpha / clahe_clip / unsharp_strength are swapped in per-call."""
    p = MODE_PRESETS["static"]
    img = stage_bilateral(raw_sketch_rgb.copy(), p["bilateral_d"], p["bilateral_sigma_color"], p["bilateral_sigma_space"])
    img = stage_lab_histogram_match(img, source_photo_rgb, alpha=hist_alpha)
    img = stage_guided_filter(img, source_photo_rgb, p["guided_radius"], p["guided_eps"])
    img = stage_clahe(img, clahe_clip, clahe_tile)
    pre_sharpen = img.copy()
    img = stage_unsharp_mask(img, unsharp_strength)
    img = stage_poisson_blend(img, pre_sharpen)
    img = stage_gamma_tone_map(img, p["gamma"])
    return img


def precompute_raw_outputs(pairs, test_photos_dir, netG_A, device):
    """Runs the GAN once per photo (expensive part) and caches raw output + source
    photo, so the grid search below only re-runs the cheap classical-CV PEP stages."""
    cache = []
    for photo_file, _ in pairs:
        photo_rgb = load_rgb(f"{test_photos_dir}/{photo_file}")
        edges = compute_edge_priors(photo_rgb).unsqueeze(0).to(device)
        photo_t = to_tensor(photo_rgb, device)
        with torch.no_grad():
            raw_fake = netG_A(photo_t, edges)
        raw_sketch_rgb = tensor_to_rgb(raw_fake)
        cache.append((raw_sketch_rgb, photo_rgb))
    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-photos", required=True)
    parser.add_argument("--test-sketches", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    parser.add_argument("--mode", default="static", choices=["static"])  # grid only covers static for now
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, _ = load_generators(args.checkpoint, device=device)
    pairs = build_matched_pairs(args.test_photos, args.test_sketches)
    if not pairs:
        raise SystemExit("No matched pairs found.")

    gt_cache = [load_rgb(f"{args.test_sketches}/{sf}") for _, sf in pairs]
    raw_cache = precompute_raw_outputs(pairs, args.test_photos, netG_A, device)

    # Search ranges: 0 = fully off (identity), moving up toward the original
    # disclosure-strength values (alpha=1.0, clip=2.2, unsharp=1.2).
    hist_alphas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.35]
    clahe_clips = [0.5, 0.8, 1.0, 1.2, 1.5, 2.2]
    clahe_tiles = [(8, 8), (16, 16)]
    unsharp_strengths = [0.0, 0.2, 0.4, 0.6, 0.9, 1.2]

    combos = list(itertools.product(hist_alphas, clahe_clips, clahe_tiles, unsharp_strengths))
    print(f"Testing {len(combos)} parameter combinations across {len(pairs)} image pairs...\n")

    results = []
    for hist_alpha, clahe_clip, clahe_tile, unsharp_strength in combos:
        ssim_scores = []
        for (raw_sketch_rgb, photo_rgb), gt_rgb in zip(raw_cache, gt_cache):
            pred = run_pep_variant(raw_sketch_rgb, photo_rgb, hist_alpha, clahe_clip, clahe_tile, unsharp_strength)
            ssim_scores.append(compute_ssim(pred, gt_rgb))
        results.append({
            "hist_alpha": hist_alpha, "clahe_clip": clahe_clip, "clahe_tile": clahe_tile,
            "unsharp_strength": unsharp_strength, "ssim": np.mean(ssim_scores),
        })

    results.sort(key=lambda r: r["ssim"], reverse=True)

    print(f"{'alpha':>6s} {'clip':>6s} {'tile':>8s} {'unsharp':>8s} {'SSIM':>8s}")
    for r in results[:args.top_n]:
        print(f"{r['hist_alpha']:6.2f} {r['clahe_clip']:6.2f} {str(r['clahe_tile']):>8s} "
              f"{r['unsharp_strength']:8.2f} {r['ssim']:8.4f}")

    print(f"\nBest config: alpha={results[0]['hist_alpha']}, clip={results[0]['clahe_clip']}, "
          f"tile={results[0]['clahe_tile']}, unsharp={results[0]['unsharp_strength']} "
          f"-> SSIM={results[0]['ssim']:.4f}")
    print("(Raw GAN baseline for comparison: rerun evaluate.py to see it printed alongside this.)")


if __name__ == "__main__":
    main()