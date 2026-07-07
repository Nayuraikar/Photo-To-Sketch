"""
Deterministic, non-learnable EPI edge priors: Sobel, Laplacian, Canny.
Must match the exact computation used during training or the generator will see
out-of-distribution inputs and produce degraded output.
"""
import cv2
import numpy as np
import torch


def compute_edge_priors(img_rgb_uint8: np.ndarray) -> torch.Tensor:
    """img_rgb_uint8: HxWx3 uint8, RGB order. Returns 3xHxW float tensor in [0,1]."""
    gray = cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2GRAY)

    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel = cv2.magnitude(sx, sy)
    sobel = sobel / (sobel.max() + 1e-6)

    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    lap = lap / (lap.max() + 1e-6)

    canny = cv2.Canny(gray, 100, 200).astype(np.float32) / 255.0

    stacked = np.stack([sobel, lap, canny], axis=0)
    return torch.from_numpy(stacked).float()
