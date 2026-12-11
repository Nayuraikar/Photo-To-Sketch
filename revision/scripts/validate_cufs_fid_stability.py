#!/usr/bin/env python3
"""Numerically cross-check stored CUFS FID using an equivalent low-rank form."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from evaluation import get_inception_features, get_inception_model, load_rgb
from compute_cufs_fid_kid import compute_fid_psd


def compute_fid_low_rank(real_features, fake_features):
    """Compute Gaussian Fréchet distance through sample-space covariance factors."""
    x = np.asarray(real_features, dtype=np.float64)
    y = np.asarray(fake_features, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("Feature arrays must be 2D with the same feature dimension")
    if min(len(x), len(y)) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("FID requires at least two finite feature vectors per set")
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    a = xc / np.sqrt(len(x) - 1.0)
    b = yc / np.sqrt(len(y) - 1.0)
    cross = a @ b.T
    singular_values = np.linalg.svd(cross, compute_uv=False)
    delta = x.mean(axis=0) - y.mean(axis=0)
    return float(delta @ delta + np.sum(a * a) + np.sum(b * b) - 2.0 * singular_values.sum())


def main():
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    real_paths = sorted(Path("eval_data/cufs_real_sketches").glob("*.jpg"))
    real_by_id = {int(p.stem.rsplit("_", 1)[1]): p for p in real_paths}
    ids = sorted(real_by_id)
    root = Path("revision/ablation/cufs_outputs")
    variants = ("raw_generator", "full_pep", "no_guided_or_lab_match")
    model = get_inception_model("cpu")
    real = [load_rgb(str(real_by_id[i])) for i in ids]
    real_features = get_inception_features(real, model, "cpu")
    subset_ids = sorted(np.random.RandomState(seed).choice(ids, size=18, replace=False).tolist())
    positions = [ids.index(i) for i in subset_ids]
    output = []
    for variant in variants:
        paths = [root / f"{i:04d}" / f"{variant}.png" for i in ids]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} generated images missing; first={missing[:3]}")
        fake_features = get_inception_features([load_rgb(str(p)) for p in paths], model, "cpu")
        for label, pos in (("matched_188", list(range(len(ids)))), ("matched_18", positions)):
            rx, fy = real_features[pos], fake_features[pos]
            psd = compute_fid_psd(rx, fy)
            low_rank = compute_fid_low_rank(rx, fy)
            output.append({
                "configuration": variant,
                "reference_set": label,
                "n_real": len(rx),
                "n_generated": len(fy),
                "fid_psd_eigendecomposition": psd,
                "fid_low_rank_svd": low_rank,
                "absolute_difference": abs(psd - low_rank),
                "feature_extractor": "ImageNet Inception V3, same resize/normalization as existing CUFS calculation",
                "status": "same features; independent algebraic evaluation of covariance term",
            })
    out_path = Path("revision/perceptual/fid_stability_validation.csv")
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    manifest = {
        "seed": seed,
        "device": "cpu",
        "sample_ids": ids,
        "matched_18_ids": subset_ids,
        "generated_root": str(root),
        "reference_dir": "eval_data/cufs_real_sketches",
        "feature_extractor": "ImageNet Inception V3; identical torchvision preprocessing to existing CUFS calculation",
        "cross_check": "same extracted features; compare 2048-dimensional PSD eigendecomposition to mathematically equivalent low-rank sample-space SVD",
        "output": str(out_path),
        "torch": torch.__version__,
    }
    Path("revision/perceptual/fid_stability_validation_manifest.json").write_text(json.dumps(manifest, indent=2))
    for row in output:
        print(row["configuration"], row["reference_set"], row["fid_psd_eigendecomposition"], row["fid_low_rank_svd"], row["absolute_difference"])


if __name__ == "__main__":
    main()
