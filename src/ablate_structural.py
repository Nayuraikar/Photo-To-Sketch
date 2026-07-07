"""
Same per-stage ablation as ablate_pep.py, but scored against the ORIGINAL PHOTO
using edge_ssim / edge_ssim_masked / landmark_distance / psnr_vs_photo / mae_vs_photo
instead of pixel SSIM against an artist-drawn sketch. Works on ANY folder of photos —
paired sketches not required — so this runs identically on testA, on Tufts, or on a
brand new unpaired dataset like FFHQ.

IMPORTANT — circularity check: stage_guided_filter and stage_lab_histogram_match
both take the source photo itself as a reference/guide during processing. A
metric that scores "closeness to the photo" will mechanically improve when a
stage's literal job is "pull output closer to the photo." This script reports
a specific config — "PEP minus guided_filter minus lab_hist_match" — so you can
see whether the improvement SURVIVES without those two photo-referencing stages.
If it does, that's much stronger non-circular evidence PEP genuinely helps
structure. If it collapses back toward raw GAN, the earlier full-PEP gain was
mostly those two stages doing their literal job, which is still a legitimate
(if less surprising) result — just report it that way rather than as general
"PEP improves structure."

NOTE ON THE NEW psnr_vs_photo / mae_vs_photo METRICS: these are photo-referenced,
not ground-truth-sketch-referenced, so they carry the SAME circularity caveat as
edge_ssim above — arguably more so, since they're plain pixel-intensity metrics
rather than edge/structure metrics. A good pencil-sketch-style output SHOULD have
very different pixel intensities/color from the photo (flat paper background,
line art vs. shaded skin tones, etc.), so a HIGH psnr_vs_photo or LOW mae_vs_photo
is not obviously "better" in the way it would be against a ground-truth sketch —
it may just mean the output stayed closer to the photo's raw intensities, which is
exactly what guided_filter/lab_hist_match are designed to do. Read these two columns
as a diagnostic on that specific mechanism, not as general output quality.
To keep this comparable in spirit to evaluate.py's SSIM convention, both are computed
on grayscale images (photo converted to gray, sketch converted to gray) — not on the
raw RGB — since comparing sketch RGB (often near-monochrome line art) to photo RGB
would be dominated by the photo's color channels rather than structure/intensity.

Usage:
  python ablate_structural.py --photos ../samples/testA --checkpoint ../checkpoints/best_model.pt --mode static
  python ablate_structural.py --photos ../samples/ffhq_subset --checkpoint ../checkpoints/best_model.pt --mode static

Requires face_landmarker.task in the working directory (see structural_fidelity.py
docstring for the download command). Runs without it too — landmark columns will
just show N/A and only edge_ssim/psnr/mae results are reported.
"""
import argparse
import os
import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr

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
# Metrics (same as structural_fidelity.py, plus psnr_vs_photo / mae_vs_photo)
# ---------------------------------------------------------------------------

def edge_map(img_rgb, low=100, high=200):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, low, high)


def edge_ssim_vs_photo(sketch_rgb, photo_rgb):
    return ssim(edge_map(sketch_rgb), edge_map(photo_rgb), data_range=255)


def edge_ssim_face_masked(sketch_rgb, photo_rgb, margin_frac=0.10):
    h, w = photo_rgb.shape[:2]
    mx, my = int(w * 0.15), int(h * 0.10)
    x0, y0, x1, y1 = mx, my, w - mx, h - my
    return edge_ssim_vs_photo(sketch_rgb[y0:y1, x0:x1], photo_rgb[y0:y1, x0:x1])


def psnr_vs_photo(sketch_rgb, photo_rgb):
    """Plain grayscale PSNR between predicted sketch and source photo.
    See module docstring circularity caveat before reading this as 'quality'."""
    sketch_gray = cv2.cvtColor(sketch_rgb, cv2.COLOR_RGB2GRAY)
    photo_gray = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2GRAY)
    return psnr(photo_gray, sketch_gray, data_range=255)


def mae_vs_photo(sketch_rgb, photo_rgb):
    """Plain grayscale MAE between predicted sketch and source photo.
    See module docstring circularity caveat before reading this as 'quality'."""
    sketch_gray = cv2.cvtColor(sketch_rgb, cv2.COLOR_RGB2GRAY).astype(float)
    photo_gray = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2GRAY).astype(float)
    return float(np.mean(np.abs(sketch_gray - photo_gray)))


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


# ---------------------------------------------------------------------------
# Scoring one config across all photos
# ---------------------------------------------------------------------------

def score_config(photo_files, photos_dir, netG_A, device, mode, skip_stages, landmarker):
    edge_scores, edge_masked_scores, lm_scores = [], [], []
    psnr_scores, mae_scores = [], []
    lm_fail = 0
    for pf in photo_files:
        photo_rgb = load_rgb(os.path.join(photos_dir, pf))
        _, pred = photo_to_sketch(photo_rgb, netG_A, device, mode=mode, skip_stages=skip_stages)
        edge_scores.append(edge_ssim_vs_photo(pred, photo_rgb))
        edge_masked_scores.append(edge_ssim_face_masked(pred, photo_rgb))
        psnr_scores.append(psnr_vs_photo(pred, photo_rgb))
        mae_scores.append(mae_vs_photo(pred, photo_rgb))
        if landmarker is not None:
            d = landmark_distance(pred, photo_rgb, landmarker)
            if d is not None:
                lm_scores.append(d)
            else:
                lm_fail += 1
    return {
        "edge_ssim": np.mean(edge_scores),
        "edge_ssim_masked": np.mean(edge_masked_scores),
        "psnr": np.mean(psnr_scores),
        "mae": np.mean(mae_scores),
        "landmark_dist": np.mean(lm_scores) if lm_scores else None,
        "lm_fail": lm_fail,
        "n": len(photo_files),
    }


def fmt(r):
    lm = f"{r['landmark_dist']:.4f}" if r["landmark_dist"] is not None else "N/A"
    return (f"{r['edge_ssim']:8.4f} {r['edge_ssim_masked']:8.4f} "
            f"{r['psnr']:8.2f} {r['mae']:8.2f} {lm:>10s}   (lm_fail {r['lm_fail']}/{r['n']})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photos", required=True, help="Folder of photos, no paired sketches needed.")
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    parser.add_argument("--mode", default="static", choices=["static", "video", "live"])
    parser.add_argument("--max-images", type=int, default=None,
                         help="Optional cap for large datasets (e.g. FFHQ) to keep runtime sane.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, _ = load_generators(args.checkpoint, device=device)

    photo_files = sorted(f for f in os.listdir(args.photos) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if not photo_files:
        raise SystemExit(f"No images found in {args.photos}")
    if args.max_images:
        photo_files = photo_files[:args.max_images]

    landmarker = None
    if MEDIAPIPE_AVAILABLE:
        landmarker = make_face_landmarker()
        if landmarker is None:
            print(f"'{FACE_LANDMARKER_MODEL_PATH}' not found — skipping landmark_dist "
                  f"(edge_ssim/psnr/mae results still run).\n")

    relevant_stages = RELEVANT_STAGES[args.mode]
    print(f"{len(photo_files)} photos, mode={args.mode}\n")
    print(f"{'Config':32s} {'EdgeSSIM':>8s} {'Masked':>8s} {'PSNR':>8s} {'MAE':>8s} {'LmDist':>10s}")

    full = score_config(photo_files, args.photos, netG_A, device, args.mode, set(), landmarker)
    print(f"{'Full PEP (all stages)':32s} {fmt(full)}")

    no_pep = score_config(photo_files, args.photos, netG_A, device, args.mode, set(relevant_stages), landmarker)
    print(f"{'No PEP (raw GAN)':32s} {fmt(no_pep)}")

    # THE CIRCULARITY CHECK — remove only the two photo-referencing stages
    circ_skip = {"guided_filter", "lab_hist_match"} & set(relevant_stages)
    if circ_skip:
        circ = score_config(photo_files, args.photos, netG_A, device, args.mode, circ_skip, landmarker)
        print(f"{'PEP minus photo-ref stages':32s} {fmt(circ)}")
        print(f"  (removed: {sorted(circ_skip)} — the two stages that use the photo as a reference/guide)")
    print()

    for stage in relevant_stages:
        r = score_config(photo_files, args.photos, netG_A, device, args.mode, {stage}, landmarker)
        print(f"{'Full PEP minus ' + stage:32s} {fmt(r)}")

    print("\nEdgeSSIM/Masked: higher = closer structural match to the photo.")
    print("PSNR/MAE: photo-referenced grayscale pixel metrics — see module docstring")
    print("  circularity caveat before reading these as general 'quality'; PSNR higher /")
    print("  MAE lower just means closer to the photo's raw intensities, which is exactly")
    print("  what guided_filter/lab_hist_match are designed to produce.")
    print("LmDist: lower = better preserved facial geometry (Procrustes-aligned).")
    print("\nInterpretation guide:")
    print("- If 'PEP minus photo-ref stages' is still much better than 'No PEP (raw GAN)',")
    print("  that's non-circular evidence PEP helps structure beyond just referencing the photo.")
    print("- If 'PEP minus photo-ref stages' collapses back near 'No PEP', the full-PEP gain was")
    print("  mostly guided_filter/lab_hist_match doing their literal job of matching the photo —")
    print("  still a legitimate result, just report it as that specific mechanism, not general PEP benefit.")
    print("- Treat PSNR/MAE the same way: a jump in PSNR or drop in MAE that disappears once")
    print("  photo-ref stages are removed is that same mechanism, not evidence of better sketches.")


if __name__ == "__main__":
    main()