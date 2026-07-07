"""
Full visual breakdown across ALL pipeline variants for one image:
  Row 1: Input photo -> Raw GAN -> each of the 7 disclosure-default PEP stages, in order
  Row 2: Raw GAN -> tuned bilateral -> tuned guided_filter -> poisson_blend -> gamma (final tuned)
  Row 3: Ground truth sketch (repeated for easy comparison against both rows' final panel)

Usage:
  python visualize_all_stages.py --photo ../samples/testA/f-007-01.jpg \
                                  --sketch ../samples/testB/F2-007-01-sz1.jpg \
                                  --checkpoint ../checkpoints/best_model.pt
"""
import argparse
import cv2
import numpy as np
import torch

from models import load_generators
from inference import load_rgb, to_tensor, tensor_to_rgb
from edge_priors import compute_edge_priors
from pep_pipeline import (
    stage_bilateral, stage_lab_histogram_match, stage_guided_filter,
    stage_clahe, stage_unsharp_mask, stage_poisson_blend, stage_gamma_tone_map,
    MODE_PRESETS,
)

# Final tuned config (coarse grid -> fine grid -> LOOCV confirmed)
TUNED_BILATERAL = dict(d=7, sigma_color=65, sigma_space=20)
TUNED_GUIDED = dict(radius=3, eps=8e-3 * (255 ** 2))


def label_image(img_rgb, text, sub=""):
    bar_h = 42 if sub else 26
    bar = np.full((bar_h, img_rgb.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(bar, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(bar, sub, (4, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (90, 90, 90), 1, cv2.LINE_AA)
    return np.vstack([bar, img_rgb])


def pad_row(panels, target_h):
    return [np.pad(p, ((0, target_h - p.shape[0]), (0, 0), (0, 0)), constant_values=255) if p.shape[0] < target_h else p
            for p in panels]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photo", required=True)
    parser.add_argument("--sketch", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    parser.add_argument("--output", default="../samples/all_stages.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, _ = load_generators(args.checkpoint, device=device)

    photo_rgb = load_rgb(args.photo)
    gt_rgb = load_rgb(args.sketch)

    edges = compute_edge_priors(photo_rgb).unsqueeze(0).to(device)
    photo_t = to_tensor(photo_rgb, device)
    with torch.no_grad():
        raw_fake = netG_A(photo_t, edges)
    raw_rgb = tensor_to_rgb(raw_fake)

    p = MODE_PRESETS["static"]

    # ---------- Row 1: original 7-stage disclosure-default pipeline, step by step ----------
    row1_panels = [label_image(photo_rgb, "Input Photo"), label_image(raw_rgb, "Raw GAN", "(no PEP)")]

    img = stage_bilateral(raw_rgb.copy(), p["bilateral_d"], p["bilateral_sigma_color"], p["bilateral_sigma_space"])
    row1_panels.append(label_image(img, "1. Bilateral", f"d={p['bilateral_d']} sc={p['bilateral_sigma_color']} ss={p['bilateral_sigma_space']}"))

    img = stage_lab_histogram_match(img, photo_rgb, alpha=p["hist_match_alpha"])
    row1_panels.append(label_image(img, "2. LAB hist match", f"alpha={p['hist_match_alpha']}"))

    img = stage_guided_filter(img, photo_rgb, p["guided_radius"], p["guided_eps"])
    row1_panels.append(label_image(img, "3. Guided filter", f"r={p['guided_radius']} eps={p['guided_eps']:.1f}"))

    img = stage_clahe(img, p["clahe_clip"], p["clahe_tile"])
    row1_panels.append(label_image(img, "4. CLAHE", f"clip={p['clahe_clip']} tile={p['clahe_tile']}"))

    pre_sharpen = img.copy()
    img = stage_unsharp_mask(img, p["unsharp_strength"])
    row1_panels.append(label_image(img, "5. Unsharp", f"strength={p['unsharp_strength']}"))

    img = stage_poisson_blend(img, pre_sharpen)
    row1_panels.append(label_image(img, "6. Poisson blend"))

    img = stage_gamma_tone_map(img, p["gamma"])
    row1_panels.append(label_image(img, "7. Gamma (FINAL)", "full disclosure pipeline"))

    row1_panels.append(label_image(gt_rgb, "Ground Truth"))

    # ---------- Row 2: final tuned config, step by step ----------
    row2_panels = [label_image(photo_rgb, "Input Photo"), label_image(raw_rgb, "Raw GAN", "(no PEP)")]

    img2 = stage_bilateral(raw_rgb.copy(), TUNED_BILATERAL["d"], TUNED_BILATERAL["sigma_color"], TUNED_BILATERAL["sigma_space"])
    row2_panels.append(label_image(img2, "1. Bilateral (tuned)",
                                    f"d={TUNED_BILATERAL['d']} sc={TUNED_BILATERAL['sigma_color']} ss={TUNED_BILATERAL['sigma_space']}"))

    img2 = stage_guided_filter(img2, photo_rgb, TUNED_GUIDED["radius"], TUNED_GUIDED["eps"])
    row2_panels.append(label_image(img2, "2. Guided filter (tuned)",
                                    f"r={TUNED_GUIDED['radius']} eps={TUNED_GUIDED['eps']:.1f}"))

    pre_sharpen2 = img2.copy()
    img2 = stage_poisson_blend(img2, pre_sharpen2)
    row2_panels.append(label_image(img2, "3. Poisson blend"))

    img2 = stage_gamma_tone_map(img2, 1.0)
    row2_panels.append(label_image(img2, "4. Gamma (FINAL)", "tuned pipeline (hist/clahe/unsharp off)"))

    # pad row2 to same panel count as row1 for a clean grid (blank filler panels)
    blank = np.full_like(row1_panels[0], 255)
    while len(row2_panels) < len(row1_panels) - 1:
        row2_panels.append(blank)
    row2_panels.append(label_image(gt_rgb, "Ground Truth"))

    # equalize heights within each row (labels have different bar heights) then stack
    h1 = max(p.shape[0] for p in row1_panels)
    h2 = max(p.shape[0] for p in row2_panels)
    row1 = np.hstack(pad_row(row1_panels, h1))
    row2 = np.hstack(pad_row(row2_panels, h2))

    # pad rows to equal width
    w = max(row1.shape[1], row2.shape[1])
    if row1.shape[1] < w:
        row1 = np.pad(row1, ((0, 0), (0, w - row1.shape[1]), (0, 0)), constant_values=255)
    if row2.shape[1] < w:
        row2 = np.pad(row2, ((0, 0), (0, w - row2.shape[1]), (0, 0)), constant_values=255)

    divider = np.full((6, w, 3), 200, dtype=np.uint8)
    composite = np.vstack([row1, divider, row2])
    cv2.imwrite(args.output, cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    print(f"Saved full stage breakdown to {args.output}")
    print("Row 1 = original 7-stage disclosure-default pipeline, step by step")
    print("Row 2 = final tuned pipeline (bilateral+guided_filter retuned, hist/clahe/unsharp disabled)")
    print("Both rows end with Ground Truth for direct comparison")


if __name__ == "__main__":
    main()
