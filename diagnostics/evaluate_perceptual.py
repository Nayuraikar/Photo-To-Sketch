"""
Computes three similarity metrics between PEP output and ground truth:
  1. Pixel SSIM (existing, from evaluate.py) — sensitive to exact tone/contrast match
  2. Edge-structure SSIM — SSIM computed on Canny edge maps only, isolating
     line/shape correctness from tonal style
  3. LPIPS — deep perceptual similarity, tolerant of contrast/tone shifts,
     more aligned with "does this look like a good sketch" than raw pixels

Usage:
  python evaluate_perceptual.py --test-photos ../samples/testA --test-sketches ../samples/testB \
                                 --checkpoint ../checkpoints/best_model.pt --mode static

Requires: pip install lpips
"""
import argparse
import cv2
import numpy as np
import torch

from models import load_generators
from inference import load_rgb, photo_to_sketch
from evaluate import build_matched_pairs, compute_ssim

try:
    import lpips
except ImportError:
    raise ImportError("Run: pip install lpips")


def edge_ssim(pred_rgb, gt_rgb):
    pred_gray = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2GRAY)
    gt_gray = cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2GRAY)
    pred_edges = cv2.Canny(pred_gray, 100, 200)
    gt_edges = cv2.Canny(gt_gray, 100, 200)
    return compute_ssim(
        np.stack([pred_edges] * 3, axis=2),
        np.stack([gt_edges] * 3, axis=2),
    )


def to_lpips_tensor(img_rgb_uint8, device):
    t = torch.from_numpy(img_rgb_uint8).permute(2, 0, 1).float() / 127.5 - 1.0
    return t.unsqueeze(0).to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-photos", required=True)
    parser.add_argument("--test-sketches", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    parser.add_argument("--mode", default="static", choices=["static", "video", "live"])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, _ = load_generators(args.checkpoint, device=device)
    pairs = build_matched_pairs(args.test_photos, args.test_sketches)
    if not pairs:
        raise SystemExit("No matched pairs found.")

    lpips_model = lpips.LPIPS(net='alex').to(device)

    metrics = {
        "raw": {"pixel_ssim": [], "edge_ssim": [], "lpips": []},
        "pep": {"pixel_ssim": [], "edge_ssim": [], "lpips": []},
    }

    for photo_file, sketch_file in pairs:
        photo_rgb = load_rgb(f"{args.test_photos}/{photo_file}")
        gt_rgb = load_rgb(f"{args.test_sketches}/{sketch_file}")
        raw_rgb, pep_rgb = photo_to_sketch(photo_rgb, netG_A, device, mode=args.mode)

        for name, pred in [("raw", raw_rgb), ("pep", pep_rgb)]:
            metrics[name]["pixel_ssim"].append(compute_ssim(pred, gt_rgb))
            metrics[name]["edge_ssim"].append(edge_ssim(pred, gt_rgb))
            with torch.no_grad():
                d = lpips_model(to_lpips_tensor(pred, device), to_lpips_tensor(gt_rgb, device))
            metrics[name]["lpips"].append(d.item())  # lower = more perceptually similar

    print(f"\nEvaluated {len(pairs)} pairs, mode={args.mode}\n")
    print(f"{'Stage':10s} {'PixelSSIM':>10s} {'EdgeSSIM':>10s} {'LPIPS':>8s}  (LPIPS: lower=better)")
    for name, label in [("raw", "Raw GAN"), ("pep", "+ PEP")]:
        m = metrics[name]
        print(f"{label:10s} {np.mean(m['pixel_ssim']):10.4f} {np.mean(m['edge_ssim']):10.4f} {np.mean(m['lpips']):8.4f}")


if __name__ == "__main__":
    main()