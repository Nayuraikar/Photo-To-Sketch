"""
Thin wrapper around the existing src/ pipeline so the Flask app never has to
duplicate or re-implement any model / PEP logic. This file only loads the
checkpoint once and exposes simple numpy-in/numpy-out helper functions.

Folder assumption (see README in webapp/ for the full layout):

    photo-to-sketch/
      checkpoints/best_model.pt
      src/               <- your existing, untouched code
      webapp/            <- this Flask app lives here
        model_service.py <- this file
        app.py
        ...

Nothing in src/ is modified. We just add src/ to sys.path and import it.
"""
import os
import sys

import cv2
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
CHECKPOINT_A_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "best_modelA.pt")
CHECKPOINT_B_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "best_modelB.pt")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from skimage.metrics import (               # noqa: E402
    structural_similarity as _ssim,
    peak_signal_noise_ratio as _psnr,
)

from models import load_generators          # noqa: E402  (from src/)
from webapp_inference import photo_to_sketch, sketch_to_photo, IMG_SIZE  # noqa: E402

_device = "cuda" if torch.cuda.is_available() else "cpu"
_netG_A = None
_netG_B = None


def get_models():
    """Lazy-load the two generators once, then reuse across requests."""
    global _netG_A, _netG_B
    if _netG_A is None or _netG_B is None:
        if not os.path.exists(CHECKPOINT_A_PATH):
            raise FileNotFoundError(
                f"Checkpoint not found at {CHECKPOINT_A_PATH}. "
                f"Make sure checkpoints/best_modelA.pt exists next to src/ and webapp/."
            )
        if not os.path.exists(CHECKPOINT_B_PATH):
            raise FileNotFoundError(
                f"Checkpoint not found at {CHECKPOINT_B_PATH}. "
                f"Make sure checkpoints/best_modelB.pt exists next to src/ and webapp/."
            )
        _netG_A, _ = load_generators(CHECKPOINT_A_PATH, device=_device)
        _, _netG_B = load_generators(CHECKPOINT_B_PATH, device=_device)
    return _netG_A, _netG_B, _device


def _resize(rgb_uint8):
    return cv2.resize(rgb_uint8, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)


def compute_regen_metrics(original_rgb: np.ndarray, regen_rgb: np.ndarray) -> dict:
    """
    Grayscale PSNR / SSIM / MAE / MSE between the regenerated (round-trip)
    photo and the original input photo. Plain pixel-intensity comparison is
    meaningful here because both images are photos.
    """
    a_gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b_gray = cv2.cvtColor(regen_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    mse = float(np.mean((a_gray - b_gray) ** 2))
    mae = float(np.mean(np.abs(a_gray - b_gray)))
    try:
        psnr_v = float(_psnr(a_gray, b_gray, data_range=255))
    except Exception:
        psnr_v = float("inf")
    ssim_v = float(_ssim(a_gray, b_gray, data_range=255))

    return {
        "PSNR": round(psnr_v, 2),
        "SSIM": round(ssim_v, 4),
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
    }


def _edge_map(rgb_uint8: np.ndarray, low: int = 100, high: int = 200) -> np.ndarray:
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, low, high)


def compute_sketch_metrics(original_rgb: np.ndarray, sketch_rgb: np.ndarray) -> dict:
    """
    Scores the sketch against the source photo. A pencil sketch (flat paper
    background, line art) has very different raw pixel intensities from a
    photo by design, so plain PSNR/MAE here is a photo-referenced diagnostic
    only (same caveat as src/ablate_structural.py's psnr_vs_photo /
    mae_vs_photo) rather than a "quality" score - EdgeSSIM (structural
    similarity of the Canny edge maps) is the more meaningful structural
    signal for this comparison.
    """
    a_gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b_gray = cv2.cvtColor(sketch_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    mae = float(np.mean(np.abs(a_gray - b_gray)))
    try:
        psnr_v = float(_psnr(a_gray, b_gray, data_range=255))
    except Exception:
        psnr_v = float("inf")

    edge_ssim_v = float(_ssim(_edge_map(original_rgb), _edge_map(sketch_rgb), data_range=255))

    return {
        "EdgeSSIM": round(edge_ssim_v, 4),
        "PSNR": round(psnr_v, 2),
        "MAE": round(mae, 2),
    }


def process_photo_bgr(frame_bgr: np.ndarray, mode: str = "static") -> dict:
    """
    Takes a raw BGR frame (as OpenCV reads it), runs the full pipeline, and
    returns the three RGB images the UI needs to display, plus two metrics
    dicts:

      original      -> the input photo (resized to model input size)
      sketch        -> photo -> netG_A -> PEP  (the "final sketch")
      regen         -> that sketch -> netG_B -> PEP  (the "regeneration" / round-trip photo)
      metrics_sketch -> EdgeSSIM / PSNR / MAE of sketch vs. original photo
      metrics_regen  -> PSNR / SSIM / MAE / MSE of regenerated photo vs. original photo
    """
    netG_A, netG_B, device = get_models()

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = _resize(rgb)

    # Generate the sketch using the standard Canny thresholds
    raw_sketch, final_sketch = photo_to_sketch(rgb, netG_A, device, mode=mode, canny_th=(100, 200))
    
    _, regen_photo = sketch_to_photo(
        raw_sketch, netG_B, device, mode=mode, 
        darken_factor=1.0, skip_denoise=True
    )

    return {
        "original": rgb,
        "sketch": final_sketch,
        "regen": regen_photo,
        "metrics_sketch": compute_sketch_metrics(rgb, final_sketch),
        "metrics_regen": compute_regen_metrics(rgb, regen_photo),
    }


def rgb_to_png_bytes(rgb_uint8: np.ndarray) -> bytes:
    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG")
    return buf.tobytes()
