"""
Leave-one-out cross-validation for the PEP parameter tuning, since no larger
held-out split exists beyond the 10 unambiguous test pairs (test_split.zip is
confirmed identical to testA/testB — see training notebook Cell 34).

For each of the 10 pairs: tune bilateral+guided_filter on the OTHER 9, then
score the held-out one with those params. Averaging the 10 held-out scores
gives an unbiased estimate of how well tuning generalizes, using only data
you already have.

Usage:
  python loocv_validate.py --test-photos ../samples/testA --test-sketches ../samples/testB \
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
    img = stage_poisson_blend(img, pre)   # <-- img and pre are IDENTICAL here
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


def tune_on_subset(raw_cache, gt_cache, indices):
    bilateral_options = [(d, sc, ss) for d in [7, 9] for sc in [75, 100] for ss in [25, 50, 75]]
    guided_options = [(r, m * (255**2)) for r in [4, 6, 8] for m in [1e-4, 5e-4, 1e-3, 5e-3]]

    best_score, best_cfg = -1, None
    for bilat, guided in itertools.product(bilateral_options, guided_options):
        scores = [compute_ssim(apply_pep(raw_cache[i][0], raw_cache[i][1], bilat, guided), gt_cache[i])
                  for i in indices]
        m = np.mean(scores)
        if m > best_score:
            best_score, best_cfg = m, (bilat, guided)
    return best_cfg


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

    n = len(pairs)
    raw_gan_scores = [compute_ssim(raw_cache[i][0], gt_cache[i]) for i in range(n)]

    print(f"Running leave-one-out CV over {n} pairs (this re-runs the grid search {n} times, may take a few minutes)...\n")

    held_out_scores = []
    for held_out_i in range(n):
        train_idx = [i for i in range(n) if i != held_out_i]
        bilat, guided = tune_on_subset(raw_cache, gt_cache, train_idx)
        held_out_pred = apply_pep(raw_cache[held_out_i][0], raw_cache[held_out_i][1], bilat, guided)
        held_out_score = compute_ssim(held_out_pred, gt_cache[held_out_i])
        held_out_scores.append(held_out_score)
        print(f"Held out pair {held_out_i} ({pairs[held_out_i][1]:25s}): "
              f"tuned on other 9 -> config={bilat},{tuple(round(x,1) if isinstance(x,float) else x for x in guided)}  "
              f"held-out SSIM={held_out_score:.4f}  raw GAN SSIM={raw_gan_scores[held_out_i]:.4f}")

    print(f"\n=== LOOCV RESULT ===")
    print(f"Mean held-out tuned-PEP SSIM: {np.mean(held_out_scores):.4f}")
    print(f"Mean raw GAN SSIM:            {np.mean(raw_gan_scores):.4f}")
    print(f"Honest generalization margin: {np.mean(held_out_scores) - np.mean(raw_gan_scores):+.4f}")
    print(f"\n(Compare this to the in-sample +0.0378 from tune_full_pep.py — if this margin")
    print(f"is meaningfully smaller or negative, the earlier number was overfit to these 10 images.)")


if __name__ == "__main__":
    main()
