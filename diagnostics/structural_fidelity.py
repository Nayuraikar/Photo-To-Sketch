"""
Measures structural fidelity of a generated sketch against the ORIGINAL PHOTO
(not an artist-drawn sketch). This directly tests "did the structural content
survive translation" rather than "does this match one artist's stylistic choices."

Because it only needs the input photo (never a paired sketch), it works on:
  - your existing paired CUFS test set
  - a brand new UNPAIRED dataset with zero ground-truth sketches
  - Tufts, or any other photo source, without needing sketch labels at all

Two complementary metrics, since they fail differently:

1. Edge-structure SSIM (photo edges vs sketch edges)
   - Cheap, no external model needed.
   - CAVEAT: a good sketch is an abstraction — it should NOT reproduce every
     texture edge in the photo (skin pores, fabric weave, background clutter).
     Penalizing "missing" texture edges would wrongly reward over-detailed,
     noisy output. This metric is best read as "are the MAJOR structural edges
     (face outline, eyes, brows, nose, mouth, jaw, hairline) present and in the
     right place" rather than "do all edges match 1:1." Use edge_ssim_masked()
     to weight this toward facial-region edges rather than background/texture.

2. Facial landmark geometric distance (photo landmarks vs sketch landmarks)
   - More directly answers "is the FACE STRUCTURE (proportions, feature
     positions) preserved" independent of style entirely — two landmark sets
     can match perfectly even if line style/shading is totally different.
   - CAVEAT: landmark detectors are trained on photos. Detection can fail or
     be noisy on raw (pre-PEP) GAN sketches, especially low-contrast ones.
     Script reports per-image detection success rate — if it's low on raw
     output, that itself is informative (structure isn't clean enough yet
     for even a landmark model to lock onto), not a script bug.

Requires: pip install mediapipe --break-system-packages
Also requires the FaceLandmarker model bundle (one-time download, ~4MB):
  curl -o face_landmarker.task -L https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
(Newer mediapipe (0.10.3x+) removed the old mp.solutions.face_mesh API in favor
of this Tasks API, which is why a model file must be fetched explicitly now.)

Usage:
  python structural_fidelity.py --photos ../samples/testA --checkpoint ../checkpoints/best_model.pt --mode static
  # Works identically on an unpaired folder of photos with no sketches at all:
  python structural_fidelity.py --photos ../samples/new_unpaired_photos --checkpoint ../checkpoints/best_model.pt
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


# ---------------------------------------------------------------------------
# Metric 1: Edge-structure SSIM against the photo itself
# ---------------------------------------------------------------------------

def edge_map(img_rgb, low=100, high=200):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, low, high)


def edge_ssim_vs_photo(sketch_rgb, photo_rgb):
    """SSIM between Canny edge maps of the sketch and of the ORIGINAL PHOTO
    (not a sketch ground truth). Answers: does the sketch's edge structure
    spatially align with the photo's actual structure."""
    sketch_edges = edge_map(sketch_rgb)
    photo_edges = edge_map(photo_rgb)
    return ssim(sketch_edges, photo_edges, data_range=255)


def edge_ssim_face_masked(sketch_rgb, photo_rgb, face_box=None, margin_frac=0.05):
    """Same as above but restricted to a face-region box, so background/texture
    edges (which a sketch should legitimately omit) don't get penalized.
    If face_box is None, uses a centered box covering ~70% of the frame as a
    rough default for CUFS-style centered portraits — replace with a real face
    detector box for off-center images."""
    h, w = photo_rgb.shape[:2]
    if face_box is None:
        mx, my = int(w * 0.15), int(h * 0.10)
        face_box = (mx, my, w - mx, h - my)
    x0, y0, x1, y1 = face_box
    s_crop = sketch_rgb[y0:y1, x0:x1]
    p_crop = photo_rgb[y0:y1, x0:x1]
    return edge_ssim_vs_photo(s_crop, p_crop)


# ---------------------------------------------------------------------------
# Metric 2: Facial landmark geometric distance
# ---------------------------------------------------------------------------

def make_face_landmarker(model_path=FACE_LANDMARKER_MODEL_PATH):
    """Builds a FaceLandmarker using the current Tasks API (mp.solutions was
    removed in recent mediapipe releases). Needs the .task model file — see
    the download command in this file's module docstring."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"'{model_path}' not found. Download it first:\n"
            f"  curl -o {model_path} -L "
            f"https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            f"face_landmarker/float16/1/face_landmarker.task"
        )
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
    )
    return mp_vision.FaceLandmarker.create_from_options(options)


def get_landmarks(img_rgb, face_mesh):
    """Returns Nx2 normalized landmark coords, or None if no face detected.
    face_mesh here is a FaceLandmarker instance (Tasks API)."""
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = face_mesh.detect(mp_image)
    if not result.face_landmarks:
        return None
    lm = result.face_landmarks[0]  # list of NormalizedLandmark for the first face
    return np.array([[p.x, p.y] for p in lm])


def procrustes_align(a, b):
    """Aligns point set b onto a (removes translation/scale/rotation) so we
    measure SHAPE difference, not just 'sketch is a bit smaller/shifted'."""
    a_mean, b_mean = a.mean(axis=0), b.mean(axis=0)
    a_c, b_c = a - a_mean, b - b_mean
    a_scale = np.sqrt((a_c ** 2).sum())
    b_scale = np.sqrt((b_c ** 2).sum())
    if a_scale < 1e-8 or b_scale < 1e-8:
        return b
    a_c /= a_scale
    b_c /= b_scale
    U, _, Vt = np.linalg.svd(b_c.T @ a_c)
    R = U @ Vt
    b_aligned = (b_c @ R) * a_scale + a_mean
    return b_aligned


def landmark_distance(sketch_rgb, photo_rgb, face_mesh):
    """Mean per-landmark Euclidean distance after Procrustes alignment.
    Lower = better preserved facial geometry. Returns None if either image's
    face isn't detected (reported separately as a detection-failure rate)."""
    photo_lm = get_landmarks(photo_rgb, face_mesh)
    sketch_lm = get_landmarks(sketch_rgb, face_mesh)
    if photo_lm is None or sketch_lm is None:
        return None, (photo_lm is not None, sketch_lm is not None)
    sketch_lm_aligned = procrustes_align(photo_lm, sketch_lm)
    dist = np.mean(np.linalg.norm(photo_lm - sketch_lm_aligned, axis=1))
    return dist, (True, True)


# ---------------------------------------------------------------------------
# Main: run across a folder of photos, no paired sketches required
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photos", required=True, help="Folder of photos. No paired sketches needed.")
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    parser.add_argument("--mode", default="static", choices=["static", "video", "live"])
    args = parser.parse_args()

    if not MEDIAPIPE_AVAILABLE:
        print("mediapipe not installed — landmark distance will be skipped.")
        print("Install with: pip install mediapipe --break-system-packages\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    netG_A, _ = load_generators(args.checkpoint, device=device)

    photo_files = [f for f in os.listdir(args.photos) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    if not photo_files:
        raise SystemExit(f"No images found in {args.photos}")

    face_mesh = None
    if MEDIAPIPE_AVAILABLE:
        try:
            face_mesh = make_face_landmarker()
        except FileNotFoundError as e:
            print(f"{e}\n\nContinuing without landmark distance (edge_ssim still runs).\n")
            face_mesh = None

    results = {
        "raw": {"edge_ssim": [], "edge_ssim_masked": [], "landmark_dist": []},
        "pep": {"edge_ssim": [], "edge_ssim_masked": [], "landmark_dist": []},
    }
    landmark_fail_count = {"raw": 0, "pep": 0}

    print(f"{'file':25s} {'raw_edgeSSIM':>13s} {'pep_edgeSSIM':>13s} {'raw_lmDist':>11s} {'pep_lmDist':>11s}")

    for photo_file in photo_files:
        photo_rgb = load_rgb(os.path.join(args.photos, photo_file))
        raw_rgb, pep_rgb = photo_to_sketch(photo_rgb, netG_A, device, mode=args.mode)

        row = {}
        for name, pred in [("raw", raw_rgb), ("pep", pep_rgb)]:
            e = edge_ssim_vs_photo(pred, photo_rgb)
            em = edge_ssim_face_masked(pred, photo_rgb)
            results[name]["edge_ssim"].append(e)
            results[name]["edge_ssim_masked"].append(em)

            if face_mesh is not None:
                d, (photo_ok, pred_ok) = landmark_distance(pred, photo_rgb, face_mesh)
                if d is not None:
                    results[name]["landmark_dist"].append(d)
                    row[name] = d
                else:
                    landmark_fail_count[name] += 1
                    row[name] = None

        print(f"{photo_file:25s} {results['raw']['edge_ssim'][-1]:13.4f} "
              f"{results['pep']['edge_ssim'][-1]:13.4f} "
              f"{('%.4f' % row.get('raw')) if row.get('raw') is not None else 'N/A':>11s} "
              f"{('%.4f' % row.get('pep')) if row.get('pep') is not None else 'N/A':>11s}")

    n = len(photo_files)
    print(f"\nEvaluated {n} photos (no paired sketches used), mode={args.mode}\n")
    print(f"{'Stage':10s} {'EdgeSSIM':>10s} {'EdgeSSIM(masked)':>18s} {'LandmarkDist':>14s} {'LM fail rate':>13s}")
    for name, label in [("raw", "Raw GAN"), ("pep", "+ PEP")]:
        r = results[name]
        lm_vals = r["landmark_dist"]
        lm_mean = f"{np.mean(lm_vals):.4f}" if lm_vals else "N/A"
        fail_rate = f"{landmark_fail_count[name]}/{n}"
        print(f"{label:10s} {np.mean(r['edge_ssim']):10.4f} {np.mean(r['edge_ssim_masked']):18.4f} "
              f"{lm_mean:>14s} {fail_rate:>13s}")

    print("\nEdgeSSIM / EdgeSSIM(masked): higher = sketch's structural edges better match the photo's.")
    print("LandmarkDist: LOWER = facial geometry better preserved (Procrustes-aligned, scale/rotation removed).")
    print("LM fail rate: how often a face couldn't be detected at all on that stage's output —")
    print("a high raw-GAN fail rate with a low PEP fail rate would itself be evidence PEP helps structure.")


if __name__ == "__main__":
    main()
