"""
Tune CLAHE clip_limit parameter to maximize structural fidelity (edge_ssim + landmark_distance)
while keeping all 7 PEP stages active. Uses LOOCV (Leave-One-Out Cross-Validation) to avoid
overfitting: searches for best clip_limit on (N-1) photos, validates on the held-out 1, repeats
for each photo. Reports the clip_limit that maximizes average held-out structural fidelity.

Usage:
  python tune_clahe_structural.py --photos ../samples/testA --checkpoint ../checkpoints/best_model.pt --mode static
  python tune_clahe_structural.py --photos ../samples/testA --checkpoint ../checkpoints/best_model.pt --mode static --max-images 10

Requires: inference.py's photo_to_sketch() to accept a clahe_clip_limit kwarg, which it
passes to pep_pipeline.py's apply_pep(..., clahe_clip_override=clahe_clip_limit). Both
files provided alongside this one already wire this up correctly.
"""
import argparse
import os
import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim

from models import load_generators
from inference import load_rgb, photo_to_sketch

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

FACE_LANDMARKER_MODEL_PATH = "face_landmarker.task"

RELEVANT_STAGES = {
    "static": ["bilateral", "lab_hist_match", "guided_filter", "clahe", "unsharp", "poisson_blend", "gamma"],
    "live": ["bilateral", "lab_hist_match", "guided_filter", "clahe", "unsharp", "poisson_blend", "gamma"],
    "video": ["laplacian_smooth", "lab_hist_match", "sat_bright_boost", "unsharp", "poisson_blend", "clahe", "gamma"],
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def edge_map(img_rgb, low=100, high=200):
    """Compute Canny edge map."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, low, high)


def edge_ssim_vs_photo(sketch_rgb, photo_rgb):
    """SSIM between edge maps of sketch and photo."""
    return ssim(edge_map(sketch_rgb), edge_map(photo_rgb), data_range=255)


def edge_ssim_face_masked(sketch_rgb, photo_rgb, margin_frac=0.10):
    """Edge SSIM computed only on face region (exclude borders)."""
    h, w = photo_rgb.shape[:2]
    mx, my = int(w * 0.15), int(h * 0.10)
    x0, y0, x1, y1 = mx, my, w - mx, h - my
    return edge_ssim_vs_photo(sketch_rgb[y0:y1, x0:x1], photo_rgb[y0:y1, x0:x1])


def make_face_landmarker(model_path=FACE_LANDMARKER_MODEL_PATH):
    """Load MediaPipe face landmarker model if available."""
    if not os.path.exists(model_path):
        return None
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
    )
    return mp_vision.FaceLandmarker.create_from_options(options)


def get_landmarks(img_rgb, landmarker):
    """Extract face landmarks from image."""
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        return None
    return np.array([[p.x, p.y] for p in result.face_landmarks[0]])


def procrustes_align(a, b):
    """
    Align point cloud b to point cloud a using Procrustes alignment.
    Removes translation, rotation, and uniform scaling.
    """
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
    """
    Mean Euclidean distance between photo and sketch landmarks (after Procrustes alignment).
    Lower is better. Returns None if landmarks can't be detected.
    """
    photo_lm = get_landmarks(photo_rgb, landmarker)
    sketch_lm = get_landmarks(sketch_rgb, landmarker)
    if photo_lm is None or sketch_lm is None:
        return None
    sketch_aligned = procrustes_align(photo_lm, sketch_lm)
    return float(np.mean(np.linalg.norm(photo_lm - sketch_aligned, axis=1)))


# ---------------------------------------------------------------------------
# Structural fidelity score
# ---------------------------------------------------------------------------

def compute_structural_score(sketch_rgb, photo_rgb, landmarker):
    """
    Composite structural fidelity score combining edge_ssim and landmark_distance.

    Formula: 0.7 * edge_ssim + 0.3 * (1 - normalized_lm_dist)

    Higher is better. Landmark distance normalized via arctan:
      - lm_dist=0.01 -> normalized_lm_dist ~ 0.95
      - lm_dist=0.10 -> normalized_lm_dist ~ 0.73
      - lm_dist=inf  -> normalized_lm_dist = 0
    """
    edge = edge_ssim_vs_photo(sketch_rgb, photo_rgb)

    lm_contrib = 0.0
    if landmarker is not None:
        lm_dist = landmark_distance(sketch_rgb, photo_rgb, landmarker)
        if lm_dist is not None:
            lm_contrib = 1.0 - (2.0 / np.pi) * np.arctan(lm_dist * 10)

    return 0.7 * edge + 0.3 * lm_contrib


# ---------------------------------------------------------------------------
# Evaluation on subset with specific clip_limit
# ---------------------------------------------------------------------------

def evaluate_clip_limit(photo_files, photos_dir, netG_A, device, mode, clip_limit, landmarker):
    """
    Generate sketches with given clip_limit on all photos in list,
    score each with structural_score, return mean.
    """
    scores = []
    for pf in photo_files:
        try:
            photo_rgb = load_rgb(os.path.join(photos_dir, pf))
            _, pred = photo_to_sketch(
                photo_rgb, netG_A, device,
                mode=mode,
                skip_stages=set(),
                clahe_clip_limit=clip_limit,  # inference.py passes this through as clahe_clip_override
            )
            score = compute_structural_score(pred, photo_rgb, landmarker)
            scores.append(score)
        except Exception as e:
            print(f"  Error on {pf}: {e}")
            continue

    return np.mean(scores) if scores else 0.0


# ---------------------------------------------------------------------------
# LOOCV tuning
# ---------------------------------------------------------------------------

def loocv_tune_clahe(photo_files, photos_dir, netG_A, device, mode, clip_limits, landmarker):
    """
    Leave-One-Out Cross-Validation for clip_limit tuning.

    For each fold:
      1. Hold out one photo as validation
      2. Search clip_limits on the remaining (N-1) photos
      3. Evaluate the best clip_limit on the held-out photo
      4. Record the held-out score

    Return the clip_limit with best average held-out score across all folds.
    """
    n = len(photo_files)
    held_out_scores = {cl: [] for cl in clip_limits}
    best_clip_per_fold = {}

    print(f"\nLOOCV Tuning: {n} folds, {len(clip_limits)} clip_limits to search each fold\n")

    for fold, held_out_idx in enumerate(range(n)):
        print(f"Fold {fold+1}/{n}: holding out {photo_files[held_out_idx]}")
        train_files = [photo_files[i] for i in range(n) if i != held_out_idx]
        val_file = photo_files[held_out_idx]

        print(f"  Searching clip_limits on {len(train_files)} training photos...")
        train_scores = {}
        for cl in clip_limits:
            score = evaluate_clip_limit(train_files, photos_dir, netG_A, device, mode, cl, landmarker)
            train_scores[cl] = score
            print(f"    clip_limit={cl:6.2f}: train_score={score:.4f}")

        best_cl = max(train_scores.keys(), key=lambda x: train_scores[x])
        print(f"  Best on training: clip_limit={best_cl:.2f} (score={train_scores[best_cl]:.4f})")

        val_score = evaluate_clip_limit([val_file], photos_dir, netG_A, device, mode, best_cl, landmarker)
        held_out_scores[best_cl].append(val_score)
        best_clip_per_fold[fold] = (best_cl, val_score)
        print(f"  Held-out validation: clip_limit={best_cl:.2f}, score={val_score:.4f}\n")

    print("\n" + "=" * 70)
    print("LOOCV Summary:")
    print("=" * 70)
    for cl in sorted(clip_limits):
        if held_out_scores[cl]:
            mean_val = np.mean(held_out_scores[cl])
            std_val = np.std(held_out_scores[cl])
            print(f"clip_limit={cl:6.2f}: avg held-out score={mean_val:.4f} +/- {std_val:.4f}  "
                  f"(n={len(held_out_scores[cl])} folds selected this value)")

    best_overall = None
    best_overall_score = -np.inf
    for cl in clip_limits:
        if held_out_scores[cl]:
            mean_val = np.mean(held_out_scores[cl])
            if mean_val > best_overall_score:
                best_overall_score = mean_val
                best_overall = cl

    print(f"\n{'='*70}")
    print(f"RECOMMENDED CLAHE CLIP_LIMIT: {best_overall:.2f}")
    print(f"Average held-out structural score: {best_overall_score:.4f}")
    print(f"{'='*70}\n")

    return best_overall


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Tune CLAHE clip_limit using LOOCV to maximize structural fidelity."
    )
    parser.add_argument("--photos", required=True,
                        help="Folder of photos (no paired sketches needed)")
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt",
                        help="Path to checkpoint file")
    parser.add_argument("--mode", default="static", choices=["static", "video", "live"],
                        help="Processing mode")
    parser.add_argument("--max-images", type=int, default=None,
                        help="Optional cap for speed (e.g., 10 for 10 folds instead of full dataset)")
    parser.add_argument("--clip-limits", type=str, default="1.0,1.5,2.0,2.5,3.0,4.0,5.0",
                        help="Comma-separated clip_limit values to search")
    args = parser.parse_args()

    clip_limits = [float(x.strip()) for x in args.clip_limits.split(",")]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    netG_A, _ = load_generators(args.checkpoint, device=device)

    photo_files = sorted(f for f in os.listdir(args.photos)
                         if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if not photo_files:
        raise SystemExit(f"No images found in {args.photos}")
    if args.max_images:
        photo_files = photo_files[:args.max_images]

    landmarker = None
    if MEDIAPIPE_AVAILABLE:
        landmarker = make_face_landmarker()
        if landmarker is None:
            print(f"'{FACE_LANDMARKER_MODEL_PATH}' not found — using edge_ssim only.\n")

    print(f"\nDataset: {len(photo_files)} photos, mode={args.mode}")
    print(f"PEP stages: {', '.join(RELEVANT_STAGES[args.mode])}")
    print(f"Searching clip_limits: {clip_limits}\n")

    best_clip_limit = loocv_tune_clahe(
        photo_files, args.photos, netG_A, device, args.mode, clip_limits, landmarker
    )

    print(f"Use --clahe-clip-limit {best_clip_limit:.2f} in your inference/production pipeline\n")
    print("Examples:")
    print("  Single inference:")
    print(f"    python inference.py --input photo.jpg --output sketch.png --clahe-clip-limit {best_clip_limit:.2f}")
    print("\n  Batch processing:")
    print("    for img in samples/*.jpg; do")
    print(f"      python inference.py --input \"$img\" --output \"output/$(basename \"$img\" .jpg).png\" --clahe-clip-limit {best_clip_limit:.2f}")
    print("    done\n")


if __name__ == "__main__":
    main()
