"""
Runs evaluate.py's matching + scoring logic once per configuration: full PEP, and
full-PEP-minus-one-stage for each stage in turn. This isolates which single stage is
responsible for the SSIM/MAE regression seen when comparing raw GAN output to full PEP.

Usage:
  python ablate_pep.py --test-photos ../samples/testA --test-sketches ../samples/testB \
                        --checkpoint ../checkpoints/best_model.pt --mode static
"""
import argparse
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr

from models import load_generators
from inference import load_rgb, photo_to_sketch
from evaluate import build_matched_pairs
from pep_pipeline import ALL_STAGES


def score_config(pairs, test_photos_dir, netG_A, device, mode, skip_stages):
    scores = {"ssim": [], "psnr": [], "mae": []}
    for photo_file, sketch_file in pairs:
        photo_rgb = load_rgb(f"{test_photos_dir}/{photo_file}")
        gt_rgb = load_rgb(f"{args.test_sketches}/{sketch_file}")
        _, pred = photo_to_sketch(photo_rgb, netG_A, device, mode=mode, skip_stages=skip_stages)
        scores["ssim"].append(ssim(pred, gt_rgb, channel_axis=2))
        scores["psnr"].append(psnr(gt_rgb, pred))
        scores["mae"].append(np.mean(np.abs(pred.astype(float) - gt_rgb.astype(float))))
    return {k: np.mean(v) for k, v in scores.items()}


if __name__ == "__main__":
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

    relevant_stages = {
        "static": ["bilateral", "lab_hist_match", "guided_filter", "clahe", "unsharp", "poisson_blend", "gamma"],
        "live": ["bilateral", "lab_hist_match", "guided_filter", "clahe", "unsharp", "poisson_blend", "gamma"],
        "video": ["laplacian_smooth", "lab_hist_match", "sat_bright_boost", "unsharp", "poisson_blend", "clahe", "gamma"],
    }[args.mode]

    print(f"{len(pairs)} matched pairs, mode={args.mode}\n")
    print(f"{'Config':28s} {'SSIM':>8s} {'PSNR':>8s} {'MAE':>8s}")

    full = score_config(pairs, args.test_photos, netG_A, device, args.mode, skip_stages=set())
    print(f"{'Full PEP (all stages)':28s} {full['ssim']:8.4f} {full['psnr']:8.2f} {full['mae']:8.2f}")

    no_pep = score_config(pairs, args.test_photos, netG_A, device, args.mode, skip_stages=set(relevant_stages))
    print(f"{'No PEP (raw GAN)':28s} {no_pep['ssim']:8.4f} {no_pep['psnr']:8.2f} {no_pep['mae']:8.2f}")
    print()

    for stage in relevant_stages:
        result = score_config(pairs, args.test_photos, netG_A, device, args.mode, skip_stages={stage})
        delta_ssim = result["ssim"] - full["ssim"]
        print(f"{'Full PEP minus ' + stage:28s} {result['ssim']:8.4f} {result['psnr']:8.2f} {result['mae']:8.2f}"
              f"   (SSIM {'+' if delta_ssim >= 0 else ''}{delta_ssim:.4f} vs full PEP)")

    print("\nA large positive SSIM delta when a stage is removed means that stage is the")
    print("main thing hurting quality — the bigger the jump toward 'No PEP' numbers when")
    print("removed, the more responsible that stage is for the overall regression.")
