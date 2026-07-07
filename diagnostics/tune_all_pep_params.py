"""
Sequential (coordinate-ascent) LOOCV tuning of every tunable PEP stage
parameter, using the same structural_score metric family ablate_structural.py
reports (edge_ssim + landmark_distance) — a param that wins here should show
up as a positive marginal contribution in ablate_structural.py's per-stage
breakdown too.

Jointly grid-searching all 7 stages x their params is combinatorially
infeasible, so this tunes ONE stage's params at a time, in pipeline order,
holding all other stages at their current best-known values (starting from
the disclosure defaults in pep_pipeline.py MODE_PRESETS['static']).

Everything here is computed INLINE in one process — no calls into
tune_clahe_structural.py's wrapper functions — to avoid any repeat of the
flat-tie issue seen there.

Usage:
  python tune_all_pep_params.py --photos ../samples/testA --checkpoint ../checkpoints/best_model.pt
  python tune_all_pep_params.py --photos ../samples/testA --checkpoint ../checkpoints/best_model.pt --quick
"""
import argparse
import os
import itertools
from collections import Counter

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim

from models import load_generators
from inference import load_rgb, to_tensor, tensor_to_rgb
from edge_priors import compute_edge_priors
from pep_pipeline import (
    stage_bilateral, stage_lab_histogram_match, stage_guided_filter,
    stage_clahe, stage_unsharp_mask, stage_poisson_blend, stage_gamma_tone_map,
)

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

FACE_LANDMARKER_MODEL_PATH = "face_landmarker.task"


# ---------------------------------------------------------------------------
# Metrics (identical logic to ablate_structural.py / tune_clahe_structural.py)
# ---------------------------------------------------------------------------

def edge_map(img_rgb, low=100, high=200):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, low, high)


def edge_ssim_vs_photo(sketch_rgb, photo_rgb):
    return ssim(edge_map(sketch_rgb), edge_map(photo_rgb), data_range=255)


def make_face_landmarker(model_path=FACE_LANDMARKER_MODEL_PATH):
    if not os.path.exists(model_path):
        return None
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options, running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1, min_face_detection_confidence=0.3, min_face_presence_confidence=0.3,
    )
    return mp_vision.FaceLandmarker.create_from_options(options)


def get_landmarks(img_rgb, landmarker):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        return None
    return np.array([[p.x, p.y] for p in result.face_landmarks[0]])


def procrustes_align(a, b):
    a_mean, b_mean = a.mean(axis=0), b.mean(axis=0)
    a_c, b_c = a - a_mean, b - b_mean
    a_scale, b_scale = np.sqrt((a_c ** 2).sum()), np.sqrt((b_c ** 2).sum())
    if a_scale < 1e-8 or b_scale < 1e-8:
        return b
    a_c /= a_scale
    b_c /= b_scale
    U, _, Vt = np.linalg.svd(b_c.T @ a_c)
    R = U @ Vt
    return (b_c @ R) * a_scale + a_mean


def landmark_distance(sketch_rgb, photo_rgb, landmarker):
    photo_lm = get_landmarks(photo_rgb, landmarker)
    sketch_lm = get_landmarks(sketch_rgb, landmarker)
    if photo_lm is None or sketch_lm is None:
        return None
    sketch_aligned = procrustes_align(photo_lm, sketch_lm)
    return float(np.mean(np.linalg.norm(photo_lm - sketch_aligned, axis=1)))


def structural_score(sketch_rgb, photo_rgb, landmarker):
    edge = edge_ssim_vs_photo(sketch_rgb, photo_rgb)
    lm_contrib = 0.0
    if landmarker is not None:
        d = landmark_distance(sketch_rgb, photo_rgb, landmarker)
        if d is not None:
            lm_contrib = 1.0 - (2.0 / np.pi) * np.arctan(d * 10)
    return 0.7 * edge + 0.3 * lm_contrib


# ---------------------------------------------------------------------------
# Full 7-stage pipeline with EVERY param passed explicitly (no MODE_PRESETS
# lookup) so we can vary exactly one stage's params at a time.
# ---------------------------------------------------------------------------

def apply_pep_explicit(raw_rgb, photo_rgb, cfg):
    img = stage_bilateral(raw_rgb.copy(), cfg["bilateral_d"],
                           cfg["bilateral_sigma_color"], cfg["bilateral_sigma_space"])
    img = stage_lab_histogram_match(img, photo_rgb, alpha=cfg["hist_match_alpha"])
    img = stage_guided_filter(img, photo_rgb, cfg["guided_radius"], cfg["guided_eps"])
    img = stage_clahe(img, cfg["clahe_clip"], cfg["clahe_tile"])
    pre_sharpen = img.copy()
    img = stage_unsharp_mask(img, cfg["unsharp_strength"])
    img = stage_poisson_blend(img, pre_sharpen, margin=cfg["poisson_margin"])
    img = stage_gamma_tone_map(img, cfg["gamma"])
    return img


# Disclosure defaults (matches pep_pipeline.py MODE_PRESETS['static'] as it
# stands today — clahe_clip already reflects the tuned value of 1.0).
# NOTE: seeded from round-1 tuning results (score 0.8078 -> 0.8789) so this
# run acts as round 2 of coordinate ascent — lets early-tuned stages
# (bilateral, hist_match_alpha) re-optimize now that later stages
# (unsharp, poisson_margin, gamma) are no longer at their untuned defaults.
DEFAULT_CFG = dict(
    bilateral_d=11, bilateral_sigma_color=100, bilateral_sigma_space=100,
    hist_match_alpha=0.05,
    guided_radius=4, guided_eps=325.125,
    clahe_clip=1.0, clahe_tile=(16, 16),
    unsharp_strength=0.2,
    poisson_margin=10,
    gamma=1.2,
)

FULL_SEARCH_SPACE = [
    ("bilateral", {
        "bilateral_d": [7, 9, 11, 13, 15],
        "bilateral_sigma_color": [75, 100, 125, 150],
        "bilateral_sigma_space": [75, 100, 125, 150],
    }),
    ("hist_match_alpha", {
        "hist_match_alpha": [0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.35, 0.5, 0.65],
    }),
    ("guided_filter", {
        "guided_radius": [2, 3, 4, 6, 8, 10, 12],
        "guided_eps": [v * (255 ** 2) for v in [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2e-2]],
    }),
    ("clahe", {
        "clahe_clip": [1.0, 1.5, 2.0, 2.5, 3.0],
    }),
    ("unsharp_strength", {
        "unsharp_strength": [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0],
    }),
    ("poisson_margin", {
        "poisson_margin": [5, 10, 15, 20, 25],
    }),
    ("gamma", {
        "gamma": [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4],
    }),
]

# Smaller grids for a fast sanity-check pass (--quick)
QUICK_SEARCH_SPACE = [
    ("bilateral", {"bilateral_d": [7, 9], "bilateral_sigma_color": [75], "bilateral_sigma_space": [75]}),
    ("hist_match_alpha", {"hist_match_alpha": [0.25, 0.35, 0.5]}),
    ("guided_filter", {"guided_radius": [6, 10], "guided_eps": [v * (255 ** 2) for v in [5e-4, 1e-3]]}),
    ("clahe", {"clahe_clip": [1.0, 1.5, 2.0]}),
    ("unsharp_strength", {"unsharp_strength": [0.4, 0.6, 0.8]}),
    ("poisson_margin", {"poisson_margin": [10, 15, 20]}),
    ("gamma", {"gamma": [0.9, 1.0, 1.1]}),
]


def score_cfg(raw_list, photo_list, cfg, landmarker):
    scores = []
    for raw, photo in zip(raw_list, photo_list):
        pred = apply_pep_explicit(raw, photo, cfg)
        scores.append(structural_score(pred, photo, landmarker))
    return float(np.mean(scores))


def loocv_tune_param_group(raw_cache, photo_cache, base_cfg, param_grid, landmarker):
    """True LOOCV: for each held-out photo, grid-search this stage's params on
    the other N-1, then score the winning combo on the held-out photo.
    Returns (most-common winning combo across folds, mean held-out score)."""
    n = len(raw_cache)
    keys = list(param_grid.keys())
    combos = list(itertools.product(*param_grid.values()))

    held_out_scores = []
    winners = []
    for held_out_i in range(n):
        train_idx = [i for i in range(n) if i != held_out_i]
        train_raw = [raw_cache[i] for i in train_idx]
        train_photo = [photo_cache[i] for i in train_idx]

        best_score, best_combo = -1.0, combos[0]
        for combo in combos:
            cfg = dict(base_cfg)
            cfg.update(dict(zip(keys, combo)))
            s = score_cfg(train_raw, train_photo, cfg, landmarker)
            if s > best_score:
                best_score, best_combo = s, combo

        cfg = dict(base_cfg)
        cfg.update(dict(zip(keys, best_combo)))
        val_pred = apply_pep_explicit(raw_cache[held_out_i], photo_cache[held_out_i], cfg)
        val_score = structural_score(val_pred, photo_cache[held_out_i], landmarker)
        held_out_scores.append(val_score)
        winners.append(best_combo)

    final_combo = Counter(winners).most_common(1)[0][0]
    return dict(zip(keys, final_combo)), float(np.mean(held_out_scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photos", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    parser.add_argument("--quick", action="store_true",
                        help="Use smaller grids for a fast sanity-check pass before the full search.")
    args = parser.parse_args()

    search_space = QUICK_SEARCH_SPACE if args.quick else FULL_SEARCH_SPACE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, _ = load_generators(args.checkpoint, device=device)

    photo_files = sorted(f for f in os.listdir(args.photos) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if not photo_files:
        raise SystemExit(f"No images found in {args.photos}")

    landmarker = make_face_landmarker() if MEDIAPIPE_AVAILABLE else None
    if MEDIAPIPE_AVAILABLE and landmarker is None:
        print(f"'{FACE_LANDMARKER_MODEL_PATH}' not found — tuning on edge_ssim only.\n")

    print(f"Precomputing raw GAN output for {len(photo_files)} photos "
          f"(done once, reused for every param combo)...")
    raw_cache, photo_cache = [], []
    for pf in photo_files:
        photo = load_rgb(os.path.join(args.photos, pf))
        edges = compute_edge_priors(photo).unsqueeze(0).to(device)
        t = to_tensor(photo, device)
        with torch.no_grad():
            raw = netG_A(t, edges)
        raw_cache.append(tensor_to_rgb(raw))
        photo_cache.append(photo)

    cfg = dict(DEFAULT_CFG)
    baseline_score = score_cfg(raw_cache, photo_cache, cfg, landmarker)
    print(f"\nStarting config (current disclosure defaults): score={baseline_score:.4f}\n")

    for stage_name, grid in search_space:
        print(f"=== Tuning {stage_name}: {grid} ===")
        best_params, held_out_score = loocv_tune_param_group(raw_cache, photo_cache, cfg, grid, landmarker)
        before = score_cfg(raw_cache, photo_cache, cfg, landmarker)
        cfg.update(best_params)
        after = score_cfg(raw_cache, photo_cache, cfg, landmarker)
        print(f"  best params: {best_params}")
        print(f"  mean held-out LOOCV score: {held_out_score:.4f}")
        print(f"  in-sample score before -> after this stage's tuning: {before:.4f} -> {after:.4f}\n")

    final_score = score_cfg(raw_cache, photo_cache, cfg, landmarker)
    print("=" * 70)
    print(f"FINAL TUNED CONFIG — in-sample score: {final_score:.4f} "
          f"(started at {baseline_score:.4f})")
    print("=" * 70)
    for k, v in cfg.items():
        print(f"  {k} = {v}")

    print("\nPaste into pep_pipeline.py MODE_PRESETS['static']:\n")
    print("    \"static\": dict(")
    print(f"        bilateral_d={cfg['bilateral_d']}, bilateral_sigma_color={cfg['bilateral_sigma_color']}, "
          f"bilateral_sigma_space={cfg['bilateral_sigma_space']},")
    print(f"        hist_match_alpha={cfg['hist_match_alpha']},")
    print(f"        guided_radius={cfg['guided_radius']}, guided_eps={cfg['guided_eps']!r},")
    print(f"        clahe_clip={cfg['clahe_clip']}, clahe_tile={cfg['clahe_tile']},")
    print(f"        unsharp_strength={cfg['unsharp_strength']},")
    print(f"        gamma={cfg['gamma']},")
    print("    ),")
    print(f"\nNOTE: poisson_margin={cfg['poisson_margin']} isn't a MODE_PRESETS field today —")
    print("stage_poisson_blend's margin is hardcoded to 15 in pep_pipeline.py's apply_pep(). If the")
    print("tuned value above differs from 15, you'd need to add a poisson_margin field to")
    print("MODE_PRESETS and thread it through apply_pep() before it actually takes effect.")

    print("\nNEXT STEP: after updating pep_pipeline.py with these values, re-run:")
    print("  python ablate_structural.py --photos ../samples/testA "
          "--checkpoint ../checkpoints/best_model.pt --mode static")
    print("and confirm every 'Full PEP minus X' row scores LOWER than 'Full PEP (all stages)' —")
    print("that's the check that every stage still has a positive marginal contribution")
    print("with the newly tuned parameters, not just the old disclosure defaults.")


if __name__ == "__main__":
    main()
