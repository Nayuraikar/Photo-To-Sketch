"""
Re-evaluates the FINAL tuned PEP config (from tune_fine_grid.py) across three
metrics: pixel SSIM, edge-structure SSIM, and LPIPS — to check whether the
visually-preferred tuned output also holds up on a human-perception-oriented
metric (LPIPS), not just pixel SSIM.

Tuned config: bilateral d=7, sigma_color=65, sigma_space=20; guided radius=3, eps=520.2

Usage:
  python evaluate_tuned_perceptual.py --test-photos ../samples/testA --test-sketches ../samples/testB \
                                       --checkpoint ../checkpoints/best_model.pt
"""
import argparse
import cv2
import numpy as np
import torch

from models import load_generators
from inference import load_rgb, to_tensor, tensor_to_rgb
from edge_priors import compute_edge_priors
from evaluate import build_matched_pairs, compute_ssim
from pep_pipeline import stage_bilateral, stage_guided_filter, stage_poisson_blend, stage_gamma_tone_map

try:
    import lpips
except ImportError:
    raise ImportError("Run: pip install lpips")

# Final tuned config, confirmed via coarse grid -> fine grid -> LOOCV
BILATERAL = dict(d=7, sigma_color=65, sigma_space=20)
GUIDED = dict(radius=3, eps=8e-3 * (255 ** 2))  # ~520.2


def apply_tuned_pep(raw, photo):
    img = stage_bilateral(raw.copy(), BILATERAL["d"], BILATERAL["sigma_color"], BILATERAL["sigma_space"])
    img = stage_guided_filter(img, photo, GUIDED["radius"], GUIDED["eps"])
    pre = img.copy()
    img = stage_poisson_blend(img, pre)
    img = stage_gamma_tone_map(img, 1.0)
    return img


def edge_ssim(pred_rgb, gt_rgb):
    pred_gray = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2GRAY)
    gt_gray = cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2GRAY)
    pred_edges = cv2.Canny(pred_gray, 100, 200)
    gt_edges = cv2.Canny(gt_gray, 100, 200)
    return compute_ssim(np.stack([pred_edges]*3, axis=2), np.stack([gt_edges]*3, axis=2))


def to_lpips_tensor(img_rgb_uint8, device):
    t = torch.from_numpy(img_rgb_uint8).permute(2, 0, 1).float() / 127.5 - 1.0
    return t.unsqueeze(0).to(device)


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
        raise SystemExit("No matched pairs found.")

    lpips_model = lpips.LPIPS(net='alex').to(device)

    metrics = {
        "raw": {"pixel_ssim": [], "edge_ssim": [], "lpips": []},
        "tuned_pep": {"pixel_ssim": [], "edge_ssim": [], "lpips": []},
    }

    print(f"{'file':25s} {'raw_ssim':>9s} {'tuned_ssim':>11s} {'raw_lpips':>10s} {'tuned_lpips':>12s}")

    for photo_file, sketch_file in pairs:
        photo_rgb = load_rgb(f"{args.test_photos}/{photo_file}")
        gt_rgb = load_rgb(f"{args.test_sketches}/{sketch_file}")

        edges = compute_edge_priors(photo_rgb).unsqueeze(0).to(device)
        photo_t = to_tensor(photo_rgb, device)
        with torch.no_grad():
            raw_fake = netG_A(photo_t, edges)
        raw_rgb = tensor_to_rgb(raw_fake)
        tuned_rgb = apply_tuned_pep(raw_rgb, photo_rgb)

        row = {}
        for name, pred in [("raw", raw_rgb), ("tuned_pep", tuned_rgb)]:
            metrics[name]["pixel_ssim"].append(compute_ssim(pred, gt_rgb))
            metrics[name]["edge_ssim"].append(edge_ssim(pred, gt_rgb))
            with torch.no_grad():
                d = lpips_model(to_lpips_tensor(pred, device), to_lpips_tensor(gt_rgb, device))
            metrics[name]["lpips"].append(d.item())
            row[name] = (metrics[name]["pixel_ssim"][-1], metrics[name]["lpips"][-1])

        print(f"{sketch_file:25s} {row['raw'][0]:9.4f} {row['tuned_pep'][0]:11.4f} "
              f"{row['raw'][1]:10.4f} {row['tuned_pep'][1]:12.4f}")

    print(f"\n{'Stage':12s} {'PixelSSIM':>10s} {'EdgeSSIM':>10s} {'LPIPS':>8s}  (LPIPS: lower=better)")
    for name, label in [("raw", "Raw GAN"), ("tuned_pep", "Tuned PEP")]:
        m = metrics[name]
        print(f"{label:12s} {np.mean(m['pixel_ssim']):10.4f} {np.mean(m['edge_ssim']):10.4f} {np.mean(m['lpips']):8.4f}")

    d_ssim = np.mean(metrics["tuned_pep"]["pixel_ssim"]) - np.mean(metrics["raw"]["pixel_ssim"])
    d_edge = np.mean(metrics["tuned_pep"]["edge_ssim"]) - np.mean(metrics["raw"]["edge_ssim"])
    d_lpips = np.mean(metrics["tuned_pep"]["lpips"]) - np.mean(metrics["raw"]["lpips"])
    print(f"\nDelta (tuned - raw): PixelSSIM {d_ssim:+.4f}  EdgeSSIM {d_edge:+.4f}  LPIPS {d_lpips:+.4f}")
    print("(Negative LPIPS delta = tuned PEP is perceptually MORE similar to ground truth = genuinely better)")
    print("(Positive LPIPS delta = tuned PEP is perceptually LESS similar = the 'looks better' impression may be")
    print(" tracking something other than ground-truth resemblance, e.g. general polish/smoothness)")


if __name__ == "__main__":
    main()
