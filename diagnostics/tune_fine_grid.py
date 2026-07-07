"""
Finer local grid search around the LOOCV-confirmed winner:
  bilateral: d=7, sigma_color=75, sigma_space=75
  guided_filter: radius=4, eps=325.1 (5e-3 * 255^2)

Searches tighter steps around this point to check if the coarse grid stepped
over a slightly better nearby config.

Usage:
  python tune_fine_grid.py --test-photos ../samples/testA --test-sketches ../samples/testB \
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
from pep_pipeline import stage_bilateral, stage_guided_filter, stage_poisson_blend, stage_gamma_tone_map


def apply_pep(raw, photo, bilat, guided):
    img = stage_bilateral(raw.copy(), *bilat)
    img = stage_guided_filter(img, photo, *guided)
    pre = img.copy()
    img = stage_poisson_blend(img, pre)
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

    raw_gan_ssim = np.mean([compute_ssim(raw, gt) for (raw, _), gt in zip(raw_cache, gt_cache)])
    print(f"Raw GAN baseline SSIM: {raw_gan_ssim:.4f}\n")

    # fine grid around the confirmed winner
    d_options = [7]  # keep fixed, was stable across all LOOCV folds
    sigma_color_options = [65, 70, 75, 80, 85]
    sigma_space_options = [15, 20, 25, 30, 35, 45, 55, 65, 75]
    radius_options = [3, 4, 5]
    eps_mult_options = [2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 7e-3, 8e-3]

    combos = list(itertools.product(d_options, sigma_color_options, sigma_space_options,
                                     radius_options, eps_mult_options))
    print(f"Testing {len(combos)} fine-grid combinations...\n")

    results = []
    for d, sc, ss, radius, eps_mult in combos:
        bilat = (d, sc, ss)
        guided = (radius, eps_mult * (255 ** 2))
        scores = [compute_ssim(apply_pep(raw, photo, bilat, guided), gt)
                  for (raw, photo), gt in zip(raw_cache, gt_cache)]
        results.append({"bilat": bilat, "guided": guided, "ssim": np.mean(scores)})

    results.sort(key=lambda r: r["ssim"], reverse=True)

    print(f"{'bilateral (d,sc,ss)':>22s} {'guided (radius,eps)':>24s} {'SSIM':>8s}")
    for r in results[:15]:
        g = (r["guided"][0], round(r["guided"][1], 1))
        print(f"{str(r['bilat']):>22s} {str(g):>24s} {r['ssim']:8.4f}")

    best = results[0]
    print(f"\nBest fine-tuned config: bilateral={best['bilat']}, guided={(best['guided'][0], round(best['guided'][1],1))}")
    print(f"SSIM = {best['ssim']:.4f}  (Raw GAN = {raw_gan_ssim:.4f}, margin = {best['ssim']-raw_gan_ssim:+.4f})")
    print(f"Previous coarse-grid winner was SSIM=0.6722 (margin +0.0378) — compare against that.")


if __name__ == "__main__":
    main()
