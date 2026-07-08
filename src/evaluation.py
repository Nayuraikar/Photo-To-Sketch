"""
evaluation.py — Final evaluation over an unpaired/unknown dataset (FFHQ held-out
subset recommended, to stay comparable with earlier G_B epoch-selection runs).

============================================================================
CHANGES IN THIS VERSION (on top of the previous fix pass)
============================================================================
1. CYCLE-CONSISTENCY FIX (unchanged from before): --recon-input defaults to
   "raw", darken_factor defaults to 1.0, both are real CLI args now.

2. IDENTITY METRIC — REPLACED, not patched:
   The old path (MediaPipe landmark bbox -> axis-aligned crop -> forced
   square resize -> FaceNet/VGGFace2) fed the recognition model
   geometrically distorted, unaligned faces. FaceNet/InceptionResnetV1 was
   trained on MTCNN-aligned crops (5-point similarity-transform alignment
   to a canonical template) — a plain bbox-crop-then-squash is a different
   input distribution than the model was ever trained to embed well, and
   degrades the embedding toward noise (near-zero / sometimes negative
   cosine similarity even for same-identity pairs).
   This version uses insightface's buffalo_l (ArcFace, w600k_r50), which
   does proper 5-point landmark alignment internally before embedding.
   This was validated directly against this exact eval set: 0/250 face
   detection failures, mean cosine similarity 0.917, no negative outliers,
   consistent with the actual visual reconstruction quality.

3. KID reports mean +/- std, FID/KID low-n warnings — unchanged.

4. Full visual report (matplotlib PNG) — unchanged, still covers all 4 tiers.

5. NOT CHANGED, on purpose: edge_ssim_vs_photo, edge_ssim_face_masked,
   psnr_vs_photo, mae_vs_photo, pixel_ssim_vs_photo, the PEP call inside
   photo_to_sketch(), the whole Tier 4 diagnostic block/labels/caveats,
   landmark_distance (still MediaPipe-based, used only for Tier 4
   diagnostics — that path was never implicated in the identity bug).

============================================================================
REQUIREMENTS
============================================================================
  pip install insightface onnxruntime opencv-python scikit-image scipy \
              matplotlib mediapipe torch torchvision

  First run will auto-download the buffalo_l model (~280MB) to
  ~/.insightface/models/buffalo_l — same as your working diagnostic script.

============================================================================
USAGE
============================================================================
  python evaluation.py \
      --photos ../samples/ffhq_holdout \
      --real-sketches-dir ../samples/cufs_real_sketches \
      --real-photos-dir ../samples/cufs_real_photos \
      --checkpoint-a ../checkpoints/best_modelA.pt \
      --checkpoint-b ../checkpoints/best_modelB.pt \
      --mode static --recon-input raw --darken-factor 1.0 --max-images 200 \
      --csv ../results/final_eval.csv --report-png ../results/evaluation_report.png
"""
import argparse
import os
import time
import csv as csv_module

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr

from models import load_generators
from inference import load_rgb, photo_to_sketch, sketch_to_photo

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

try:
    from torchvision.models import inception_v3, Inception_V3_Weights
    TORCHVISION_INCEPTION_AVAILABLE = True
except ImportError:
    TORCHVISION_INCEPTION_AVAILABLE = False

try:
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


# ============================================================================
# PATH CONFIGURATION
# ============================================================================
PATHS = dict(
    photos_dir="../eval_data/ffhq_test",
    real_sketches_dir="../eval_data/cufs_real_sketches",
    real_photos_dir="../eval_data/cufs_real_photos",
    checkpoint_a="../checkpoints/best_modelA.pt",
    checkpoint_b="../checkpoints/best_modelB.pt",
    face_landmarker="face_landmarker.task",
    results_csv="../results/final_eval.csv",
    report_png="../results/evaluation_report.png",
)

FACE_LANDMARKER_MODEL_PATH = PATHS["face_landmarker"]
FID_MIN_RECOMMENDED_N = 200


# ---------------------------------------------------------------------------
# Tier 4 (diagnostic) — photo-referenced metrics, forward direction only.
# UNCHANGED.
# ---------------------------------------------------------------------------

def to_gray(img_rgb):
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)


def edge_map(img_rgb, low=100, high=200):
    return cv2.Canny(to_gray(img_rgb), low, high)


def edge_ssim_vs_photo(pred_rgb, photo_rgb):
    return ssim(edge_map(pred_rgb), edge_map(photo_rgb), data_range=255)


def edge_ssim_face_masked(pred_rgb, photo_rgb):
    h, w = photo_rgb.shape[:2]
    mx, my = int(w * 0.15), int(h * 0.10)
    x0, y0, x1, y1 = mx, my, w - mx, h - my
    return edge_ssim_vs_photo(pred_rgb[y0:y1, x0:x1], photo_rgb[y0:y1, x0:x1])


def psnr_vs_photo(pred_rgb, photo_rgb):
    return psnr(to_gray(photo_rgb), to_gray(pred_rgb), data_range=255)


def mae_vs_photo(pred_rgb, photo_rgb):
    a = to_gray(photo_rgb).astype(float)
    b = to_gray(pred_rgb).astype(float)
    return float(np.mean(np.abs(a - b)))


def pixel_ssim_vs_photo(pred_rgb, photo_rgb):
    return ssim(to_gray(photo_rgb), to_gray(pred_rgb), data_range=255)


def make_face_landmarker(model_path=FACE_LANDMARKER_MODEL_PATH):
    if not MEDIAPIPE_AVAILABLE or not os.path.exists(model_path):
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


def landmark_distance(pred_rgb, photo_rgb, landmarker):
    photo_lm = get_landmarks(photo_rgb, landmarker)
    pred_lm = get_landmarks(pred_rgb, landmarker)
    if photo_lm is None or pred_lm is None:
        return None
    pred_aligned = procrustes_align(photo_lm, pred_lm)
    return float(np.mean(np.linalg.norm(photo_lm - pred_aligned, axis=1)))


# ---------------------------------------------------------------------------
# Tier 1 — FID / KID vs. real target-domain images. UNCHANGED.
# ---------------------------------------------------------------------------

def get_inception_model(device):
    if not TORCHVISION_INCEPTION_AVAILABLE:
        return None
    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    return model


def _inception_preprocess(img_rgb_uint8, device):
    t = torch.from_numpy(img_rgb_uint8).permute(2, 0, 1).float() / 255.0
    t = F.interpolate(t.unsqueeze(0), size=(299, 299), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return ((t.to(device) - mean) / std)


def get_inception_features(img_list, model, device, batch_size=32):
    feats = []
    with torch.no_grad():
        for i in range(0, len(img_list), batch_size):
            batch = img_list[i:i + batch_size]
            tensors = torch.cat([_inception_preprocess(im, device) for im in batch], dim=0)
            out = model(tensors)
            feats.append(out.cpu().numpy())
    return np.concatenate(feats, axis=0)


def compute_fid(feats_real, feats_fake, eps=1e-6):
    mu1, sigma1 = feats_real.mean(axis=0), np.cov(feats_real, rowvar=False)
    mu2, sigma2 = feats_fake.mean(axis=0), np.cov(feats_fake, rowvar=False)
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1 @ sigma2)
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
        if isinstance(covmean, tuple):
            covmean = covmean[0]
        covmean = covmean.real
    fid = diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)
    return float(fid)


def _poly_kernel(x, y, degree=3, gamma=None, coef0=1.0):
    if gamma is None:
        gamma = 1.0 / x.shape[1]
    return (gamma * (x @ y.T) + coef0) ** degree


def compute_kid(feats_real, feats_fake, subset_size=100, num_subsets=10, seed=0):
    rng = np.random.RandomState(seed)
    n_real, n_fake = feats_real.shape[0], feats_fake.shape[0]
    subset_size = min(subset_size, n_real, n_fake)
    if subset_size < 2:
        return None, None
    scores = []
    for _ in range(num_subsets):
        idx_r = rng.choice(n_real, subset_size, replace=False)
        idx_f = rng.choice(n_fake, subset_size, replace=False)
        x, y = feats_real[idx_r], feats_fake[idx_f]
        m = subset_size
        Kxx = _poly_kernel(x, x)
        Kyy = _poly_kernel(y, y)
        Kxy = _poly_kernel(x, y)
        sum_xx = (Kxx.sum() - np.trace(Kxx)) / (m * (m - 1))
        sum_yy = (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1))
        sum_xy = Kxy.sum() / (m * m)
        scores.append(sum_xx + sum_yy - 2 * sum_xy)
    return float(np.mean(scores)), float(np.std(scores))


def load_image_folder(folder, max_images=None):
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if max_images:
        files = files[:max_images]
    return [load_rgb(os.path.join(folder, f)) for f in files]


# ---------------------------------------------------------------------------
# Tier 2 — Identity preservation. REPLACED: insightface/ArcFace (buffalo_l),
# same model + alignment as the validated diagnostic script. Does its own
# detection + 5-point alignment internally — no MediaPipe bbox needed here.
# ---------------------------------------------------------------------------

def get_identity_model(device):
    if not INSIGHTFACE_AVAILABLE:
        return None
    provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    app = FaceAnalysis(name="buffalo_l", providers=[provider])
    app.prepare(ctx_id=0 if device == "cuda" else -1, det_size=(256, 256))
    return app


def face_embedding(img_rgb, face_app):
    """Runs insightface's own detection + landmark alignment + embedding.
    Returns (embedding_or_None, detected_bool)."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    faces = face_app.get(img_bgr)
    if not faces:
        return None, False
    return faces[0].normed_embedding, True


def identity_similarity(photo_rgb, recon_rgb, face_app, device=None, landmarker=None):
    """Cosine similarity between ArcFace face embeddings. Higher = more
    likely the same identity was preserved through sketch -> photo
    reconstruction. Returns (similarity_or_None, both_detected_bool)."""
    try:
        e1, d1 = face_embedding(photo_rgb, face_app)
        e2, d2 = face_embedding(recon_rgb, face_app)
    except Exception:
        return None, False
    if e1 is None or e2 is None:
        return None, False
    denom = (np.linalg.norm(e1) * np.linalg.norm(e2))
    if denom < 1e-8:
        return None, False
    return float(np.dot(e1, e2) / denom), (d1 and d2)


# ---------------------------------------------------------------------------
# FPS timing — UNCHANGED.
# ---------------------------------------------------------------------------

def time_forward_pass(fn, n_runs, device, warmup=5):
    for _ in range(warmup):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n_runs):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    ms_per_run = (elapsed / n_runs) * 1000
    return ms_per_run, 1000.0 / ms_per_run


def measure_fps(sample_photo_rgb, sample_sketch_rgb, netG_A, netG_B, device,
                 mode, darken_factor, denoise_h, denoise_hcolor, skip_denoise, n_runs=50):
    from edge_priors import compute_edge_priors
    from inference import to_tensor

    photo_edges = compute_edge_priors(sample_photo_rgb).unsqueeze(0).to(device)
    photo_t = to_tensor(sample_photo_rgb, device)
    sketch_edges = compute_edge_priors(sample_sketch_rgb).unsqueeze(0).to(device)
    sketch_t = to_tensor(sample_sketch_rgb, device)

    with torch.no_grad():
        model_a_ms, model_a_fps = time_forward_pass(
            lambda: netG_A(photo_t, photo_edges), n_runs, device)
        model_b_ms, model_b_fps = time_forward_pass(
            lambda: netG_B(sketch_t, sketch_edges), n_runs, device)

    pipeline_a_ms, pipeline_a_fps = time_forward_pass(
        lambda: photo_to_sketch(sample_photo_rgb, netG_A, device, mode=mode), n_runs, device)
    pipeline_b_ms, pipeline_b_fps = time_forward_pass(
        lambda: sketch_to_photo(sample_sketch_rgb, netG_B, device, mode=mode,
                                 darken_factor=darken_factor, denoise_h=denoise_h,
                                 denoise_hcolor=denoise_hcolor, skip_denoise=skip_denoise),
        n_runs, device)

    return {
        "model_A_ms": model_a_ms, "model_A_fps": model_a_fps,
        "model_B_ms": model_b_ms, "model_B_fps": model_b_fps,
        "pipeline_A_ms": pipeline_a_ms, "pipeline_A_fps": pipeline_a_fps,
        "pipeline_B_ms": pipeline_b_ms, "pipeline_B_fps": pipeline_b_fps,
    }


# ---------------------------------------------------------------------------
# Main per-image evaluation loop
# ---------------------------------------------------------------------------

def evaluate(photo_files, photos_dir, netG_A, netG_B, device, mode,
             recon_input, landmarker, identity_model,
             darken_factor, denoise_h, denoise_hcolor, skip_denoise):
    per_image = []
    generated_sketches = []
    generated_photos = []
    identity_used_crop_count = 0
    identity_total_count = 0

    for pf in photo_files:
        photo_rgb = load_rgb(os.path.join(photos_dir, pf))

        raw_sketch, pep_sketch = photo_to_sketch(photo_rgb, netG_A, device, mode=mode)
        generated_sketches.append(pep_sketch)

        row = {"file": pf}
        for label, sketch in (("raw", raw_sketch), ("pep", pep_sketch)):
            row[f"sketch_{label}_edge_ssim"] = edge_ssim_vs_photo(sketch, photo_rgb)
            row[f"sketch_{label}_edge_ssim_masked"] = edge_ssim_face_masked(sketch, photo_rgb)
            row[f"sketch_{label}_psnr_vs_photo"] = psnr_vs_photo(sketch, photo_rgb)
            row[f"sketch_{label}_mae_vs_photo"] = mae_vs_photo(sketch, photo_rgb)
            if landmarker is not None:
                d = landmark_distance(sketch, photo_rgb, landmarker)
                row[f"sketch_{label}_landmark_dist"] = d

        recon_src = raw_sketch if recon_input == "raw" else pep_sketch
        _, recon_photo = sketch_to_photo(
            recon_src, netG_B, device, mode=mode,
            darken_factor=darken_factor, denoise_h=denoise_h,
            denoise_hcolor=denoise_hcolor, skip_denoise=skip_denoise,
        )
        generated_photos.append(recon_photo)

        row["recon_ssim"] = pixel_ssim_vs_photo(recon_photo, photo_rgb)
        row["recon_psnr"] = psnr_vs_photo(recon_photo, photo_rgb)
        row["recon_mae"] = mae_vs_photo(recon_photo, photo_rgb)
        row["recon_edge_ssim"] = edge_ssim_vs_photo(recon_photo, photo_rgb)

        if identity_model is not None:
            sim, both_detected = identity_similarity(photo_rgb, recon_photo, identity_model)
            row["identity_similarity"] = sim
            identity_total_count += 1
            if both_detected:
                identity_used_crop_count += 1

        per_image.append(row)

    return per_image, generated_sketches, generated_photos, identity_used_crop_count, identity_total_count


def summarize(per_image, key):
    vals = [r[key] for r in per_image if r.get(key) is not None]
    return (np.mean(vals), np.std(vals), len(vals)) if vals else (None, None, 0)


def run_darken_sweep(photo_files, photos_dir, netG_A, netG_B, device, mode,
                      recon_input, darken_values, denoise_h, denoise_hcolor, skip_denoise):
    results = {}
    for dv in darken_values:
        ssim_vals, psnr_vals, mae_vals, edge_vals = [], [], [], []
        for pf in photo_files:
            photo_rgb = load_rgb(os.path.join(photos_dir, pf))
            raw_sketch, pep_sketch = photo_to_sketch(photo_rgb, netG_A, device, mode=mode)
            recon_src = raw_sketch if recon_input == "raw" else pep_sketch
            _, recon_photo = sketch_to_photo(
                recon_src, netG_B, device, mode=mode,
                darken_factor=dv, denoise_h=denoise_h,
                denoise_hcolor=denoise_hcolor, skip_denoise=skip_denoise,
            )
            ssim_vals.append(pixel_ssim_vs_photo(recon_photo, photo_rgb))
            psnr_vals.append(psnr_vs_photo(recon_photo, photo_rgb))
            mae_vals.append(mae_vs_photo(recon_photo, photo_rgb))
            edge_vals.append(edge_ssim_vs_photo(recon_photo, photo_rgb))
        results[dv] = dict(
            ssim=(np.mean(ssim_vals), np.std(ssim_vals)),
            psnr=(np.mean(psnr_vals), np.std(psnr_vals)),
            mae=(np.mean(mae_vals), np.std(mae_vals)),
            edge_ssim=(np.mean(edge_vals), np.std(edge_vals)),
        )
    return results


def build_visual_report(out_path, fid_kid_results, real_sketch_n, real_photo_n,
                         per_image, darken_sweep_results, recon_input, darken_factor_used,
                         identity_used_crop_count, identity_total_count):
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib not installed — skipping visual report.\n")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    ax = axes[0]
    labels, vals = [], []
    if "fwd_fid" in fid_kid_results:
        labels.append(f"Fwd FID\n(n_real={real_sketch_n})")
        vals.append(fid_kid_results["fwd_fid"])
    if "rev_fid" in fid_kid_results:
        labels.append(f"Rev FID\n(n_real={real_photo_n})")
        vals.append(fid_kid_results["rev_fid"])
    if labels:
        bars = ax.bar(labels, vals, color=["#4C72B0", "#DD8452"][:len(labels)])
        ax.set_ylabel("FID (lower = better)")
        ax.set_title("Tier 1: FID vs. real target-domain images")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom")
    else:
        ax.text(0.5, 0.5, "FID/KID skipped", ha="center", va="center")
        ax.set_title("Tier 1: FID (skipped)")

    ax = axes[1]
    id_vals = [r["identity_similarity"] for r in per_image if r.get("identity_similarity") is not None]
    if id_vals:
        ax.hist(id_vals, bins=20, color="#55A868", edgecolor="black")
        ax.axvline(np.mean(id_vals), color="red", linestyle="--",
                   label=f"mean={np.mean(id_vals):.3f}")
        crop_note = f"{identity_used_crop_count}/{identity_total_count} both faces detected" if identity_total_count else ""
        ax.set_title(f"Tier 2: Identity cosine similarity (ArcFace)\n({crop_note})")
        ax.set_xlabel("cosine similarity")
        ax.set_ylabel("count")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Identity scoring skipped", ha="center", va="center")
        ax.set_title("Tier 2: Identity (skipped)")

    ax = axes[2]
    if darken_sweep_results:
        dvs = sorted(darken_sweep_results.keys())
        ssim_means = [darken_sweep_results[d]["ssim"][0] for d in dvs]
        ssim_stds = [darken_sweep_results[d]["ssim"][1] for d in dvs]
        ax.errorbar(dvs, ssim_means, yerr=ssim_stds, marker="o", color="#C44E52", capsize=4)
        ax.set_xlabel("darken_factor")
        ax.set_ylabel("recon_ssim")
        ax.set_title(f"Tier 3: Cycle-consistency SSIM vs. darken_factor\n(recon_input='{recon_input}')")
        ax.axhline(0.80, color="gray", linestyle=":", label="reference: SSIM 0.80")
        ax.legend()
    else:
        ssim_m, _, _ = summarize(per_image, "recon_ssim")
        psnr_m, _, _ = summarize(per_image, "recon_psnr")
        edge_m, _, _ = summarize(per_image, "recon_edge_ssim")
        mae_m, _, _ = summarize(per_image, "recon_mae")
        metrics = ["SSIM", "EdgeSSIM"]
        vals2 = [ssim_m, edge_m]
        bars = ax.bar(metrics, vals2, color="#C44E52")
        for b, v in zip(bars, vals2):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom")
        ax.set_ylim(0, 1)
        ax.set_title(f"Tier 3: Cycle-consistency (recon_input='{recon_input}',\n"
                     f"darken_factor={darken_factor_used})\nPSNR={psnr_m:.1f}  MAE={mae_m:.1f}")

    ax = axes[3]
    e_raw, _, _ = summarize(per_image, "sketch_raw_edge_ssim")
    e_pep, _, _ = summarize(per_image, "sketch_pep_edge_ssim")
    m_raw, _, _ = summarize(per_image, "sketch_raw_edge_ssim_masked")
    m_pep, _, _ = summarize(per_image, "sketch_pep_edge_ssim_masked")
    labels4 = ["EdgeSSIM", "EdgeSSIM\n(masked)"]
    raw_vals = [e_raw, m_raw]
    pep_vals = [e_pep, m_pep]
    x = np.arange(len(labels4))
    width = 0.35
    ax.bar(x - width / 2, raw_vals, width, label="raw (no PEP)", color="#8172B2")
    ax.bar(x + width / 2, pep_vals, width, label="PEP", color="#937860")
    ax.set_xticks(x)
    ax.set_xticklabels(labels4)
    ax.set_ylim(0, 1)
    ax.set_title("Tier 4 (diagnostic): PEP vs. raw GAN\n(photo-referenced, see circularity caveat)")
    ax.legend()

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Visual report saved to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photos", default=PATHS["photos_dir"])
    parser.add_argument("--real-sketches-dir", default=PATHS["real_sketches_dir"])
    parser.add_argument("--real-photos-dir", default=PATHS["real_photos_dir"])
    parser.add_argument("--checkpoint-a", default=PATHS["checkpoint_a"])
    parser.add_argument("--checkpoint-b", default=PATHS["checkpoint_b"])
    parser.add_argument("--face-landmarker", default=PATHS["face_landmarker"])
    parser.add_argument("--mode", default="static", choices=["static", "video", "live"])
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--fid-kid-max-images", type=int, default=None)
    parser.add_argument("--recon-input", default="raw", choices=["raw", "pep"])
    parser.add_argument("--darken-factor", type=float, default=1.0)
    parser.add_argument("--denoise-h", type=float, default=10)
    parser.add_argument("--denoise-hcolor", type=float, default=10)
    parser.add_argument("--skip-denoise", action="store_true")
    parser.add_argument("--darken-sweep", type=str, default=None)
    parser.add_argument("--fps-runs", type=int, default=50)
    parser.add_argument("--skip-fid-kid", action="store_true")
    parser.add_argument("--skip-identity", action="store_true")
    parser.add_argument("--csv", default=PATHS["results_csv"])
    parser.add_argument("--report-png", default=PATHS["report_png"])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    netG_A, _ = load_generators(args.checkpoint_a, device=device)
    _, netG_B = load_generators(args.checkpoint_b, device=device)

    photo_files = sorted(f for f in os.listdir(args.photos) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if not photo_files:
        raise SystemExit(f"No images found in {args.photos}")
    if args.max_images:
        photo_files = photo_files[:args.max_images]

    landmarker = make_face_landmarker(args.face_landmarker)
    if MEDIAPIPE_AVAILABLE and landmarker is None:
        print(f"'{args.face_landmarker}' not found — landmark_dist (Tier 4 only) will be skipped.\n")
    elif not MEDIAPIPE_AVAILABLE:
        print("mediapipe not installed — landmark_dist (Tier 4 only) skipped.\n")

    identity_model = None
    if not args.skip_identity:
        if not INSIGHTFACE_AVAILABLE:
            print("insightface not installed — identity_similarity will be skipped. "
                  "Install with: pip install insightface onnxruntime\n")
        else:
            identity_model = get_identity_model(device)

    print(f"Evaluating {len(photo_files)} images from {args.photos} "
          f"(mode={args.mode}, recon_input={args.recon_input}, "
          f"darken_factor={args.darken_factor}, skip_denoise={args.skip_denoise})\n")

    per_image, gen_sketches, gen_photos, id_crop_n, id_total_n = evaluate(
        photo_files, args.photos, netG_A, netG_B, device,
        args.mode, args.recon_input, landmarker, identity_model,
        args.darken_factor, args.denoise_h, args.denoise_hcolor, args.skip_denoise)

    fid_kid_results = {}
    real_sketch_n = real_photo_n = 0
    if not args.skip_fid_kid:
        if not TORCHVISION_INCEPTION_AVAILABLE:
            print("torchvision Inception weights unavailable — FID/KID skipped.\n")
        else:
            inception = get_inception_model(device)

            if args.real_sketches_dir and os.path.isdir(args.real_sketches_dir):
                real_sketches = load_image_folder(args.real_sketches_dir, args.fid_kid_max_images)
                real_sketch_n = len(real_sketches)
                if real_sketch_n < FID_MIN_RECOMMENDED_N or len(gen_sketches) < FID_MIN_RECOMMENDED_N:
                    print(f"WARNING: forward FID/KID reference set has only {real_sketch_n} real "
                          f"and {len(gen_sketches)} generated images — below the recommended "
                          f"~{FID_MIN_RECOMMENDED_N}+.\n")
                feats_real = get_inception_features(real_sketches, inception, device)
                feats_fake = get_inception_features(gen_sketches, inception, device)
                fid_kid_results["fwd_fid"] = compute_fid(feats_real, feats_fake)
                kid_mean, kid_std = compute_kid(feats_real, feats_fake)
                fid_kid_results["fwd_kid"] = kid_mean
                fid_kid_results["fwd_kid_std"] = kid_std
            else:
                print("No --real-sketches-dir provided/found — forward FID/KID skipped.\n")

            if args.real_photos_dir and os.path.isdir(args.real_photos_dir):
                real_photos = load_image_folder(args.real_photos_dir, args.fid_kid_max_images)
                real_photo_n = len(real_photos)
                if real_photo_n < FID_MIN_RECOMMENDED_N or len(gen_photos) < FID_MIN_RECOMMENDED_N:
                    print(f"WARNING: reverse FID/KID reference set has only {real_photo_n} real "
                          f"and {len(gen_photos)} generated images — below the recommended "
                          f"~{FID_MIN_RECOMMENDED_N}+.\n")
                feats_real_p = get_inception_features(real_photos, inception, device)
                feats_fake_p = get_inception_features(gen_photos, inception, device)
                fid_kid_results["rev_fid"] = compute_fid(feats_real_p, feats_fake_p)
                kid_mean_p, kid_std_p = compute_kid(feats_real_p, feats_fake_p)
                fid_kid_results["rev_kid"] = kid_mean_p
                fid_kid_results["rev_kid_std"] = kid_std_p
            else:
                print("No --real-photos-dir provided/found — reverse FID/KID skipped.\n")

    darken_sweep_results = None
    if args.darken_sweep:
        darken_values = [float(x) for x in args.darken_sweep.split(",")]
        print(f"Running darken_factor sweep over {darken_values}...\n")
        darken_sweep_results = run_darken_sweep(
            photo_files, args.photos, netG_A, netG_B, device, args.mode,
            args.recon_input, darken_values, args.denoise_h, args.denoise_hcolor, args.skip_denoise)

    first_photo = load_rgb(os.path.join(args.photos, photo_files[0]))
    _, first_pep_sketch = photo_to_sketch(first_photo, netG_A, device, mode=args.mode)
    fps = measure_fps(first_photo, first_pep_sketch, netG_A, netG_B, device,
                       args.mode, args.darken_factor, args.denoise_h,
                       args.denoise_hcolor, args.skip_denoise, n_runs=args.fps_runs)

    print("=" * 78)
    print("TIER 1 — FID / KID vs. real target-domain images (PRIMARY, non-circular)")
    print("=" * 78)
    if "fwd_fid" in fid_kid_results:
        print(f"Forward (sketch domain):  FID = {fid_kid_results['fwd_fid']:.3f}   "
              f"KID = {fid_kid_results['fwd_kid']:.5f} (+/- {fid_kid_results['fwd_kid_std']:.5f})   "
              f"n_real={real_sketch_n}")
    else:
        print("Forward (sketch domain):  skipped (no real sketches provided)")
    if "rev_fid" in fid_kid_results:
        print(f"Reverse (photo domain):   FID = {fid_kid_results['rev_fid']:.3f}   "
              f"KID = {fid_kid_results['rev_kid']:.5f} (+/- {fid_kid_results['rev_kid_std']:.5f})   "
              f"n_real={real_photo_n}")
    else:
        print("Reverse (photo domain):   skipped (no real photos provided)")
    print("Lower = better for both FID and KID.\n")

    print("=" * 78)
    print("TIER 2 — Identity preservation, sketch -> photo (InsightFace/ArcFace, buffalo_l)")
    print("=" * 78)
    if identity_model is not None:
        idm, ids, idn = summarize(per_image, "identity_similarity")
        if idm is not None:
            crop_note = f"{id_crop_n}/{id_total_n} pairs had both faces detected" if id_total_n else ""
            print(f"Cosine similarity: {idm:.4f}  (+/- {ids:.4f}, n={idn})  — higher = better")
            print(f"({crop_note})")
        else:
            print("No usable face detections for identity scoring.")
    else:
        print("Skipped (insightface not installed or --skip-identity set).")
    print()

    print("=" * 78)
    print("TIER 3 — Cycle-consistency (round-trip), sketch -> photo")
    print(f"(input to netG_B = '{args.recon_input}' pre-PEP sketch by default; "
          f"darken_factor={args.darken_factor}, skip_denoise={args.skip_denoise})")
    print("=" * 78)
    ssim_m, ssim_s, n = summarize(per_image, "recon_ssim")
    psnr_m, psnr_s, _ = summarize(per_image, "recon_psnr")
    mae_m, mae_s, _ = summarize(per_image, "recon_mae")
    edge_m, edge_s, _ = summarize(per_image, "recon_edge_ssim")
    print(f"SSIM:      {ssim_m:.4f}  (+/- {ssim_s:.4f}, n={n})")
    print(f"PSNR:      {psnr_m:.2f}  (+/- {psnr_s:.2f})")
    print(f"MAE:       {mae_m:.2f}  (+/- {mae_s:.2f})")
    print(f"EdgeSSIM:  {edge_m:.4f}  (+/- {edge_s:.4f})")
    print("This is cycle-consistency (the training objective applied at test time), "
          "not general reconstruction quality.\n")

    if darken_sweep_results:
        print("-" * 78)
        print("DARKEN-FACTOR SWEEP (cycle-consistency only)")
        print("-" * 78)
        print(f"{'darken_factor':>14s} {'SSIM':>10s} {'PSNR':>8s} {'MAE':>8s} {'EdgeSSIM':>10s}")
        for dv in sorted(darken_sweep_results.keys()):
            r = darken_sweep_results[dv]
            print(f"{dv:14.2f} {r['ssim'][0]:10.4f} {r['psnr'][0]:8.2f} "
                  f"{r['mae'][0]:8.2f} {r['edge_ssim'][0]:10.4f}")
        print()

    print("=" * 78)
    print("TIER 4 — DIAGNOSTIC ONLY: photo-referenced structural metrics, photo -> sketch")
    print("=" * 78)
    print(f"{'':6s} {'EdgeSSIM':>10s} {'Masked':>10s} {'PSNR':>8s} {'MAE':>8s} {'LmDist':>10s}")
    for label in ("raw", "pep"):
        e, e_std, n = summarize(per_image, f"sketch_{label}_edge_ssim")
        m, m_std, _ = summarize(per_image, f"sketch_{label}_edge_ssim_masked")
        p, p_std, _ = summarize(per_image, f"sketch_{label}_psnr_vs_photo")
        a, a_std, _ = summarize(per_image, f"sketch_{label}_mae_vs_photo")
        l, l_std, l_n = summarize(per_image, f"sketch_{label}_landmark_dist")
        lm_str = f"{l:.4f}" if l is not None else "N/A"
        print(f"{label:6s} {e:10.4f} {m:10.4f} {p:8.2f} {a:8.2f} {lm_str:>10s}   (n={n}, lm_n={l_n})")
    e_raw, _, _ = summarize(per_image, "sketch_raw_edge_ssim")
    e_pep, _, _ = summarize(per_image, "sketch_pep_edge_ssim")
    print(f"\nPEP delta on edge_ssim: {e_pep - e_raw:+.4f}  (diagnostic — see caveat above)")

    print("\n" + "=" * 78)
    print("FPS")
    print("=" * 78)
    print(f"netG_A   model: {fps['model_A_fps']:6.2f} FPS ({fps['model_A_ms']:.2f} ms)   "
          f"pipeline: {fps['pipeline_A_fps']:6.2f} FPS ({fps['pipeline_A_ms']:.2f} ms)")
    print(f"netG_B   model: {fps['model_B_fps']:6.2f} FPS ({fps['model_B_ms']:.2f} ms)   "
          f"pipeline: {fps['pipeline_B_fps']:6.2f} FPS ({fps['pipeline_B_ms']:.2f} ms)")

    if args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        keys = sorted({k for row in per_image for k in row.keys()})
        with open(args.csv, "w", newline="") as f:
            writer = csv_module.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(per_image)
        print(f"\nPer-image results saved to {args.csv}")

        if fid_kid_results:
            summary_csv = os.path.splitext(args.csv)[0] + "_summary.csv"
            with open(summary_csv, "w", newline="") as f:
                writer = csv_module.writer(f)
                writer.writerow(["metric", "value"])
                for k, v in fid_kid_results.items():
                    writer.writerow([k, v])
            print(f"FID/KID summary saved to {summary_csv}")

    build_visual_report(
        args.report_png, fid_kid_results, real_sketch_n, real_photo_n,
        per_image, darken_sweep_results, args.recon_input, args.darken_factor,
        id_crop_n, id_total_n,
    )


if __name__ == "__main__":
    main()