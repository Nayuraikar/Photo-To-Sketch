"""
Measures cycle-consistency: Photo -> Sketch (netG_A + PEP) -> Photo (netG_B + PEP),
then compares the reconstructed photo back against the original input photo.

This is a distinct claim from sketch fidelity (Module 3/PEP quality) — it tests
whether Module 4's round trip preserves subject identity/structure, which is what
the disclosure's forensic-verification and dementia-care use cases actually depend on.

Reports both a flat mean and an outlier-excluded mean (median absolute deviation /
modified z-score), so one broken reconstruction doesn't misrepresent the rest.

Usage:
  python evaluate_cycle_consistency.py --test-photos ../samples/testA \
                                        --checkpoint ../checkpoints/best_model.pt --mode static

Requires: pip install lpips (already installed if you ran evaluate_perceptual.py)
"""
import argparse
import os
import numpy as np
import torch

from models import load_generators
from inference import load_rgb, photo_to_sketch, sketch_to_photo
from evaluate import compute_ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

try:
    import lpips
except ImportError:
    raise ImportError("Run: pip install lpips")


def to_lpips_tensor(img_rgb_uint8, device):
    t = torch.from_numpy(img_rgb_uint8).permute(2, 0, 1).float() / 127.5 - 1.0
    return t.unsqueeze(0).to(device)


def robust_summary(name, values, higher_is_better=True):
    """Flags outliers via modified z-score (Iglewicz & Hoaglin), threshold 3.5,
    and reports mean both with and without them."""
    values = np.array(values)
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    modified_z = 0.6745 * (values - median) / (mad + 1e-9)
    outlier_mask = np.abs(modified_z) > 3.5

    print(f"\n{name}:")
    print(f"  All {len(values)} images   -> mean={values.mean():.4f}  median={median:.4f}")
    if outlier_mask.any():
        idx = np.where(outlier_mask)[0]
        print(f"  Outliers flagged at index {list(idx)} ({outlier_mask.sum()} total, |z|>3.5)")
        clean = values[~outlier_mask]
        print(f"  Excluding outliers ({len(clean)} images) -> mean={clean.mean():.4f}")
    else:
        print("  No statistical outliers flagged.")
    return outlier_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-photos", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    parser.add_argument("--mode", default="static", choices=["static", "video", "live"])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, netG_B = load_generators(args.checkpoint, device=device)
    lpips_model = lpips.LPIPS(net='alex').to(device)

    photo_files = [f for f in os.listdir(args.test_photos) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    if not photo_files:
        raise SystemExit(f"No image files found in {args.test_photos}")

    scores = {"ssim": [], "psnr": [], "lpips": []}

    for photo_file in photo_files:
        photo_path = os.path.join(args.test_photos, photo_file)
        original_rgb = load_rgb(photo_path)

        # Forward: Photo -> Sketch
        _, sketch_rgb = photo_to_sketch(original_rgb, netG_A, device, mode=args.mode)

        # Reverse: Sketch -> Photo (applies Module 4's darken + NL-means preprocessing internally)
        _, reconstructed_rgb = sketch_to_photo(sketch_rgb, netG_B, device, mode=args.mode)

        scores["ssim"].append(compute_ssim(reconstructed_rgb, original_rgb))
        scores["psnr"].append(psnr(original_rgb, reconstructed_rgb))
        with torch.no_grad():
            d = lpips_model(to_lpips_tensor(reconstructed_rgb, device), to_lpips_tensor(original_rgb, device))
        scores["lpips"].append(d.item())

        print(f"{photo_file:20s} SSIM={scores['ssim'][-1]:.4f}  PSNR={scores['psnr'][-1]:6.2f}  "
              f"LPIPS={scores['lpips'][-1]:.4f}")

    print(f"\nEvaluated {len(photo_files)} images, mode={args.mode}")

    robust_summary("SSIM (higher=better)", scores["ssim"])
    robust_summary("PSNR (higher=better)", scores["psnr"])
    robust_summary("LPIPS (lower=better)", scores["lpips"])


if __name__ == "__main__":
    main()