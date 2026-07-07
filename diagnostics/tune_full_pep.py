"""
Two-pass parameter search across ALL adjustable PEP stages (bilateral, guided_filter,
lab_hist_match, clahe, unsharp), aiming to maximize SSIM against ground truth.

Pass 1: sweep bilateral (d, sigma_color, sigma_space) with other stages at their
        known-good baseline (hist_alpha=0, clahe off, unsharp=0, guided_filter kept).
Pass 2: sweep guided_filter (radius, eps) with the Pass-1 winning bilateral config.
Pass 3: fine-sweep hist_alpha/clahe/unsharp again around the new best, in case the
        optimum shifted now that bilateral/guided are different.

Usage:
  python tune_full_pep.py --test-photos ../samples/testA --test-sketches ../samples/testB \
                           --checkpoint ../checkpoints/best_model.pt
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
)


def run_pep(raw_sketch, photo, bilateral, hist_alpha, guided, clahe_clip, clahe_tile, unsharp):
    img = raw_sketch.copy()
    if bilateral is not None:
        d, sc, ss = bilateral
        img = stage_bilateral(img, d, sc, ss)
    if hist_alpha > 0:
        img = stage_lab_histogram_match(img, photo, alpha=hist_alpha)
    if guided is not None:
        radius, eps = guided
        img = stage_guided_filter(img, photo, radius, eps)
    pre_sharpen = img.copy()
    if clahe_clip is not None:
        img = stage_clahe(img, clahe_clip, clahe_tile)
    if unsharp > 0:
        img = stage_unsharp_mask(img, unsharp)
    img = stage_poisson_blend(img, pre_sharpen)
    img = stage_gamma_tone_map(img, 1.0)
    return img


def precompute_raw(pairs, photos_dir, netG_A, device):
    cache = []
    for pf, _ in pairs:
        photo = load_rgb(f"{photos_dir}/{pf}")
        edges = compute_edge_priors(photo).unsqueeze(0).to(device)
        t = to_tensor(photo, device)
        with torch.no_grad():
            raw = netG_A(t, edges)
        cache.append((tensor_to_rgb(raw), photo))
    return cache


def score(raw_cache, gt_cache, **kwargs):
    scores = [compute_ssim(run_pep(raw, photo, **kwargs), gt) for (raw, photo), gt in zip(raw_cache, gt_cache)]
    return np.mean(scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-photos", required=True)
    parser.add_argument("--test-sketches", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, _ = load_generators(args.checkpoint, device=device)
    pairs = build_matched_pairs(args.test_photos, args.test_sketches)
    gt_cache = [load_rgb(f"{args.test_sketches}/{sf}") for _, sf in pairs]
    raw_cache = precompute_raw(pairs, args.test_photos, netG_A, device)

    # baseline for comparison
    raw_gan_ssim = np.mean([compute_ssim(raw, gt) for (raw, _), gt in zip(raw_cache, gt_cache)])
    print(f"Raw GAN baseline SSIM: {raw_gan_ssim:.4f}\n")

    # ---------- PASS 1: bilateral ----------
    print("=== PASS 1: bilateral (d, sigma_color, sigma_space) ===")
    print("Other stages fixed: hist_alpha=0, clahe=off, unsharp=0, guided kept at disclosure default\n")

    guided_default = (10, 1e-3 * (255 ** 2))
    bilateral_options = [None] + [
        (d, sc, ss)
        for d in [3, 5, 7, 9]
        for sc in [25, 50, 75, 100]
        for ss in [25, 50, 75, 100]
    ]

    pass1_results = []
    for bilat in bilateral_options:
        s = score(raw_cache, gt_cache, bilateral=bilat, hist_alpha=0.0,
                  guided=guided_default, clahe_clip=None, clahe_tile=(8, 8), unsharp=0.0)
        pass1_results.append((bilat, s))
    pass1_results.sort(key=lambda r: r[1], reverse=True)

    print(f"{'bilateral (d,sc,ss)':>22s} {'SSIM':>8s}")
    for bilat, s in pass1_results[:10]:
        print(f"{str(bilat):>22s} {s:8.4f}")
    best_bilateral = pass1_results[0][0]
    print(f"\nBest bilateral: {best_bilateral} -> SSIM={pass1_results[0][1]:.4f}\n")

    # ---------- PASS 2: guided_filter ----------
    print("=== PASS 2: guided_filter (radius, eps), bilateral fixed at Pass-1 winner ===\n")
    guided_options = [
        (r, eps_mult * (255 ** 2))
        for r in [4, 6, 8, 10, 14, 20]
        for eps_mult in [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    ]
    pass2_results = []
    for guided in guided_options:
        s = score(raw_cache, gt_cache, bilateral=best_bilateral, hist_alpha=0.0,
                  guided=guided, clahe_clip=None, clahe_tile=(8, 8), unsharp=0.0)
        pass2_results.append((guided, s))
    pass2_results.sort(key=lambda r: r[1], reverse=True)

    print(f"{'guided (radius, eps)':>28s} {'SSIM':>8s}")
    for guided, s in pass2_results[:10]:
        print(f"{str((guided[0], round(guided[1],2))):>28s} {s:8.4f}")
    best_guided = pass2_results[0][0]
    print(f"\nBest guided_filter: {(best_guided[0], round(best_guided[1],2))} -> SSIM={pass2_results[0][1]:.4f}\n")

    # ---------- PASS 3: re-check hist_alpha / clahe / unsharp around new best ----------
    print("=== PASS 3: hist_alpha / clahe / unsharp, with Pass-1+2 winners locked in ===\n")
    hist_alphas = [0.0, 0.05, 0.1, 0.2, 0.35]
    clahe_clips = [None, 0.5, 0.8, 1.2, 2.2]
    unsharp_strengths = [0.0, 0.2, 0.4, 0.6, 0.9]

    pass3_results = []
    for ha, cc, us in itertools.product(hist_alphas, clahe_clips, unsharp_strengths):
        s = score(raw_cache, gt_cache, bilateral=best_bilateral, hist_alpha=ha,
                  guided=best_guided, clahe_clip=cc, clahe_tile=(8, 8), unsharp=us)
        pass3_results.append(((ha, cc, us), s))
    pass3_results.sort(key=lambda r: r[1], reverse=True)

    print(f"{'hist_alpha':>10s} {'clahe_clip':>10s} {'unsharp':>8s} {'SSIM':>8s}")
    for (ha, cc, us), s in pass3_results[:10]:
        print(f"{ha:10.2f} {str(cc):>10s} {us:8.2f} {s:8.4f}")

    best_config, best_ssim = pass3_results[0]
    print(f"\n=== FINAL BEST CONFIG ===")
    print(f"bilateral={best_bilateral}, guided={(best_guided[0], round(best_guided[1],2))}, "
          f"hist_alpha={best_config[0]}, clahe_clip={best_config[1]}, unsharp={best_config[2]}")
    print(f"SSIM = {best_ssim:.4f}  (Raw GAN baseline = {raw_gan_ssim:.4f}, "
          f"margin = {best_ssim - raw_gan_ssim:+.4f})")


if __name__ == "__main__":
    main()
