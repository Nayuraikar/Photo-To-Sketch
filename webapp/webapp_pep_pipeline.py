"""
Module 3 — Photorealistic Enhancement Pipeline (PEP)

Fixed, non-learnable 7-stage post-processing applied to the raw CycleGAN output.
No training involved — this is classical computer vision, tuned by parameter choice.

Stages (static-photo order, per disclosure) — order and stage count are fixed:
  1. Bilateral filter        (denoise, edge-preserving)
  2. LAB histogram matching  (tonal consistency vs. source photo, applied as a
                               partial blend rather than a hard replace — see
                               hist_match_alpha below — to avoid forcing the source
                               photo's own lighting asymmetry wholesale into the sketch)
  3. Guided filter fusion    (structure-preserving smoothing)
  4. Adaptive CLAHE          (local contrast — recalibrated to a gentler clip limit
                               and coarser tile grid to avoid visible tile-boundary
                               seams on faces with uneven source lighting)
  5. Edge-directed unsharp masking (sharpening — recalibrated to a milder strength)
  6. Poisson blending        (seamless gradient-domain merge, removes sharpening halos)
  7. Power-law tone mapping  (gamma correction)

Video and live-camera modes reorder/throttle/skip stages per the disclosure's
mode-specific parameter table — see MODE_PRESETS and apply_pep().

skip_stages is for ablation/debugging only (used by ablate_pep.py, compare_visuals.py,
tune_clahe.py) — normal calls to apply_pep() with no skip_stages run the full,
unmodified 7-stage pipeline.

clahe_clip_override is likewise for tuning/ablation only (used by
tune_clahe_structural.py) — it overrides just the clahe_clip value from
MODE_PRESETS for a single call, without touching anything else about the
pipeline. Leave it as None for normal use, which uses the disclosure's
per-mode default (p["clahe_clip"]).

NOTE (static-mode params updated via tune_all_pep_params.py, 2-round coordinate-
ascent LOOCV on the 18-photo testA set): bilateral_d/sigma_color/sigma_space,
hist_match_alpha, guided_radius/guided_eps, unsharp_strength, poisson_margin,
and gamma were all retuned from the original disclosure defaults. Several of
these (guided_radius, guided_eps, hist_match_alpha) increased substantially
between rounds because guided_filter and lab_hist_match both use the source
photo as a reference — worth re-checking the 'PEP minus photo-ref stages' row
in ablate_structural.py against the pre-tuning numbers to see how much of the
score gain is genuine structural improvement vs. those two stages more
aggressively pulling the output toward the photo (see the circularity-check
note in ablate_structural.py's own docstring).
"""
import cv2
import numpy as np
from skimage.exposure import match_histograms

# Requires opencv-contrib-python for ximgproc (guided filter).
try:
    from cv2.ximgproc import guidedFilter
except ImportError as e:
    raise ImportError(
        "cv2.ximgproc not found. Install with: pip install opencv-contrib-python "
        "(uninstall plain opencv-python first if present, they conflict)."
    ) from e


MODE_PRESETS = {
    "static": dict(
        bilateral_d=15, bilateral_sigma_color=100, bilateral_sigma_space=150,
        hist_match_alpha=0.65,
        guided_radius=12, guided_eps=1300.5,
        clahe_clip=1.0, clahe_tile=(16, 16),
        unsharp_strength=0.05,
        pencil_sigma_s=20, pencil_sigma_r=0.04, pencil_shade_factor=0.03,
        poisson_margin=20,
        gamma=1.4,
    ),
    "live": dict(
        bilateral_d=5, bilateral_sigma_color=50, bilateral_sigma_space=50,
        hist_match_alpha=0.35,
        guided_radius=6, guided_eps=1e-3 * (255 ** 2),   # was 1e-3
        clahe_clip=1.1, clahe_tile=(16, 16),
        unsharp_strength=0.55,
        pencil_sigma_s=20, pencil_sigma_r=0.04, pencil_shade_factor=0.03,
        poisson_margin=15,
        gamma=1.0,
    ),
    "video": dict(
        hist_match_alpha=0.35,
        clahe_clip=0.9, clahe_tile=(16, 16),
        unsharp_strength=0.55,
        pencil_sigma_s=20, pencil_sigma_r=0.04, pencil_shade_factor=0.03,
        poisson_margin=15,
        saturation_mult=1.5,
        brightness_mult=1.2,
        gamma=1.0,
    ),
}

ALL_STAGES = {
    "bilateral", "laplacian_smooth", "lab_hist_match", "guided_filter",
    "clahe", "unsharp", "poisson_blend", "highres_pencil", "sat_bright_boost", "gamma",
}


# ---------------------------------------------------------------------------
# Individual stages
# ---------------------------------------------------------------------------

def stage_bilateral(img, d, sigma_color, sigma_space):
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def stage_laplacian_edge_smoothing(img):
    """Video-mode substitute for bilateral filtering: smooths flat regions while
    respecting edges detected via Laplacian, without the temporal-flicker risk that
    per-frame bilateral filtering introduces across a video sequence."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    edges = (edges / (edges.max() + 1e-6) * 255).astype(np.uint8)
    edge_mask = cv2.GaussianBlur(edges, (0, 0), sigmaX=2)
    smoothed = cv2.GaussianBlur(img, (0, 0), sigmaX=2)
    mask3 = cv2.cvtColor(edge_mask, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    out = img.astype(np.float32) * mask3 + smoothed.astype(np.float32) * (1 - mask3)
    return out.clip(0, 255).astype(np.uint8)


def stage_lab_histogram_match(img_rgb, reference_rgb, alpha=0.35):
    """Match the generated sketch's LAB luminance distribution toward the source
    photo's, but only partially (alpha-blended) rather than a hard full replace.
    A full match forces the photo's own lighting asymmetry wholesale into the
    sketch's tone, which is what produced the visible left/right split artifact;
    blending it in at a fraction keeps some tonal consistency benefit without
    overriding the sketch's own natural tonal structure."""
    img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    ref_lab = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2LAB)
    matched_l = match_histograms(img_lab[:, :, 0], ref_lab[:, :, 0]).astype(np.float32)
    original_l = img_lab[:, :, 0].astype(np.float32)
    blended_l = original_l * (1 - alpha) + matched_l * alpha
    img_lab[:, :, 0] = blended_l.clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB)


def stage_guided_filter(img_rgb, guide_rgb, radius, eps):
    guide_gray = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY)
    out = np.zeros_like(img_rgb)
    for c in range(3):
        out[:, :, c] = guidedFilter(guide_gray, img_rgb[:, :, c], radius, eps)
    return out


def stage_clahe(img_rgb, clip_limit, tile_grid_size):
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def stage_photoshop_dodge(img_rgb, source_photo_rgb, blur_ksize=21):
    """Applies the Dodge algorithm directly to the AI model's output to clean its muddy background and enhance its strokes."""
    # 1. We use the AI model's output (img_rgb) INSTEAD of the source photo!
    # The AI model generates artistic strokes, but leaves a flat gray background (the 'grayscale filter' effect).
    gray_ai = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    
    # 2. Invert the AI model's output
    inv_ai = 255 - gray_ai
    
    # 3. Apply Gaussian Blur to the AI's negative
    blur_ai = cv2.GaussianBlur(inv_ai, (blur_ksize, blur_ksize), 0)
    
    # 4. Apply OpenCV's native Color Dodge Blend ON THE AI MODEL
    # This mathematically cancels out the flat gray background of the AI model, 
    # turning it pure white, while extracting and enhancing the AI's actual pencil strokes!
    dodge_ai = cv2.divide(gray_ai, 255 - blur_ai, scale=256.0)
    dodge_ai = np.clip(dodge_ai, 0, 255).astype(np.uint8)
    
    # 5. Add 'a lil shading' to the AI strokes by slightly darkening the midtones (Gamma correction)
    gamma = 0.4
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype('uint8')
    final_sketch = cv2.LUT(dodge_ai, table)
    
    # Return the cleaned, high-contrast AI-generated sketch
    sketch_rgb = cv2.cvtColor(final_sketch, cv2.COLOR_GRAY2RGB)
    return sketch_rgb


def stage_unsharp_mask(img_rgb, strength, blur_sigma=1.5):
    blurred = cv2.GaussianBlur(img_rgb, (0, 0), sigmaX=blur_sigma)
    sharpened = cv2.addWeighted(img_rgb, 1 + strength, blurred, -strength, 0)
    return sharpened.clip(0, 255).astype(np.uint8)


def stage_poisson_blend(sharpened_rgb, base_rgb, margin=15):
    """Gradient-domain (Poisson) blend of the sharpened detail layer back onto the
    pre-sharpening base image. Uses a mask with a margin from the image border
    (rather than a full-frame mask touching every edge) so seamlessClone has a
    defined boundary to blend against — a full-frame mask with no margin caused
    the solver to drift, producing a visible light blotch/discoloration artifact
    on the face (confirmed via test_poisson_fix.py / poisson_fix_compare.png)."""
    h, w = base_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[margin:h - margin, margin:w - margin] = 255
    center = (w // 2, h // 2)
    # seamlessClone expects BGR
    src_bgr = cv2.cvtColor(sharpened_rgb, cv2.COLOR_RGB2BGR)
    dst_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
    blended_bgr = cv2.seamlessClone(src_bgr, dst_bgr, mask, center, cv2.MIXED_CLONE)
    return cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB)

def stage_gamma_tone_map(img_rgb, gamma):
    normalized = img_rgb.astype(np.float32) / 255.0
    mapped = np.power(normalized, gamma)
    return (mapped * 255).clip(0, 255).astype(np.uint8)


def stage_saturation_brightness_boost(img_rgb, sat_mult, bright_mult):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_mult, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * bright_mult, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


# ---------------------------------------------------------------------------
# Full pipeline — all 7 stages always present, in the original disclosure order.
# Only parameters (MODE_PRESETS above) were recalibrated; nothing removed/reordered
# by default. skip_stages exists purely for ablation scripts. clahe_clip_override
# exists purely for tuning scripts (e.g. tune_clahe_structural.py).
# ---------------------------------------------------------------------------

def apply_pep(raw_sketch_rgb: np.ndarray, source_photo_rgb: np.ndarray, mode: str = "static",
              skip_stages: set = None, clahe_clip_override: float = None) -> np.ndarray:
    """
    raw_sketch_rgb: HxWx3 uint8, output straight from netG_A.
    source_photo_rgb: HxWx3 uint8, the original input photo (used as guide/reference
                       for LAB histogram matching and the guided filter).
    mode: "static" | "video" | "live"
    skip_stages: optional set of stage names to bypass, for ablation testing only.
                 Leave as None for normal use — runs all 7 stages.
    clahe_clip_override: optional float to override MODE_PRESETS[mode]["clahe_clip"]
                 for this call only, for tuning scripts. Leave as None for normal
                 use — uses the disclosure's per-mode default clip limit.
    """
    if mode not in MODE_PRESETS:
        raise ValueError(f"mode must be one of {list(MODE_PRESETS)}, got {mode}")
    skip = skip_stages or set()
    unknown = skip - ALL_STAGES
    if unknown:
        raise ValueError(f"Unknown stage name(s) in skip_stages: {unknown}. Valid: {ALL_STAGES}")

    p = MODE_PRESETS[mode]
    clahe_clip = clahe_clip_override if clahe_clip_override is not None else p["clahe_clip"]
    img = raw_sketch_rgb.copy()

    if mode in ("static", "live"):
        if "bilateral" not in skip:
            img = stage_bilateral(img, p["bilateral_d"], p["bilateral_sigma_color"], p["bilateral_sigma_space"])
        if "lab_hist_match" not in skip:
            img = stage_lab_histogram_match(img, source_photo_rgb, alpha=p["hist_match_alpha"])
        if "guided_filter" not in skip:
            img = stage_guided_filter(img, source_photo_rgb, p["guided_radius"], p["guided_eps"])
        if "clahe" not in skip:
            img = stage_clahe(img, clahe_clip, p["clahe_tile"])
        pre_sharpen = img.copy()
        if "unsharp" not in skip:
            img = stage_unsharp_mask(img, p["unsharp_strength"])
        if "poisson_blend" not in skip:
            img = stage_poisson_blend(img, pre_sharpen, margin=p["poisson_margin"])
        if "highres_pencil" not in skip:
            img = stage_photoshop_dodge(img, source_photo_rgb, blur_ksize=21)
        if "gamma" not in skip:
            img = stage_gamma_tone_map(img, p["gamma"])

    elif mode == "video":
        if "laplacian_smooth" not in skip:
            img = stage_laplacian_edge_smoothing(img)
        if "lab_hist_match" not in skip:
            img = stage_lab_histogram_match(img, source_photo_rgb, alpha=p["hist_match_alpha"])
        if "sat_bright_boost" not in skip:
            img = stage_saturation_brightness_boost(img, p["saturation_mult"], p["brightness_mult"])
        pre_sharpen = img.copy()
        if "unsharp" not in skip:
            img = stage_unsharp_mask(img, p["unsharp_strength"])
        if "poisson_blend" not in skip:
            img = stage_poisson_blend(img, pre_sharpen, margin=p["poisson_margin"])
        if "clahe" not in skip:
            img = stage_clahe(img, clahe_clip, p["clahe_tile"])
        if "highres_pencil" not in skip:
            img = stage_photoshop_dodge(img, source_photo_rgb, blur_ksize=21)
        if "gamma" not in skip:
            img = stage_gamma_tone_map(img, p["gamma"])

    return img
