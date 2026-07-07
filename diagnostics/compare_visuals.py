"""
Generates a side-by-side visual comparison for one test image across:
  1. Raw GAN output (no PEP at all)
  2. Full PEP (all 7 stages) — the "bad" config
  3. PEP minus {clahe, lab_hist_match, unsharp} — the "good" config we just confirmed numerically
  4. Ground truth sketch

Usage:
  python compare_visuals.py --photo ../samples/testA/f-007-01.jpg --sketch ../samples/testB/F2-007-01-sz1.jpg --checkpoint ../checkpoints/best_model.pt
"""
import argparse
import cv2
import numpy as np
import torch

from models import load_generators
from inference import load_rgb, photo_to_sketch

LABELS = ["Input Photo", "Raw GAN (no PEP)", "Full PEP (all 7)", "PEP minus 3 bad stages",
          "PEP minus 3 + no guided_filter", "Ground Truth Sketch"]


def label_image(img_rgb, text):
    img = img_rgb.copy()
    bar = np.full((30, img.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(bar, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photo", required=True)
    parser.add_argument("--sketch", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    parser.add_argument("--output", default="../samples/comparison.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, _ = load_generators(args.checkpoint, device=device)

    photo_rgb = load_rgb(args.photo)
    gt_rgb = load_rgb(args.sketch)

    raw_rgb, full_pep_rgb = photo_to_sketch(photo_rgb, netG_A, device, mode="static", skip_stages=set())
    _, good_pep_rgb = photo_to_sketch(photo_rgb, netG_A, device, mode="static",
                                       skip_stages={"clahe", "lab_hist_match", "unsharp"})
    _, no_guided_rgb = photo_to_sketch(photo_rgb, netG_A, device, mode="static",
                                        skip_stages={"clahe", "lab_hist_match", "unsharp", "guided_filter"})

    panels = [
        label_image(photo_rgb, LABELS[0]),
        label_image(raw_rgb, LABELS[1]),
        label_image(full_pep_rgb, LABELS[2]),
        label_image(good_pep_rgb, LABELS[3]),
        label_image(no_guided_rgb, LABELS[4]),
        label_image(gt_rgb, LABELS[5]),
    ]
    composite = np.hstack(panels)
    cv2.imwrite(args.output, cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    print(f"Saved comparison to {args.output}")


if __name__ == "__main__":
    main()
