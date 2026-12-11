#!/usr/bin/env python3
"""Compute Inception FID/KID for stored CUFS generator variants."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from evaluation import compute_kid, get_inception_features, get_inception_model, load_rgb


def compute_fid_psd(real_features, fake_features):
    """Symmetric PSD eigendecomposition form, avoiding sqrtm(Sigma1 Sigma2)."""
    x = np.asarray(real_features, dtype=np.float64)
    y = np.asarray(fake_features, dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite Inception features")
    mu_x, mu_y = x.mean(0), y.mean(0)
    c_x, c_y = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    ex, ux = np.linalg.eigh((c_x + c_x.T) * 0.5)
    root_x = (ux * np.sqrt(np.clip(ex, 0.0, None))) @ ux.T
    middle = root_x @ c_y @ root_x
    ev = np.linalg.eigvalsh((middle + middle.T) * 0.5)
    trace_root = np.sqrt(np.clip(ev, 0.0, None)).sum()
    delta = mu_x - mu_y
    return float(delta @ delta + np.trace(c_x) + np.trace(c_y) - 2.0 * trace_root)


def main():
    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = "cpu"
    real_paths = sorted(Path("eval_data/cufs_real_sketches").glob("*.jpg"))
    real_ids = {int(p.stem.rsplit("_", 1)[1]): p for p in real_paths}
    variant_names = ["raw_generator", "full_pep", "no_guided_or_lab_match"]
    root = Path("revision/ablation/cufs_outputs")
    variants = {name: {i: root / f"{i:04d}" / f"{name}.png" for i in real_ids} for name in variant_names}
    missing = [str(p) for d in variants.values() for p in d.values() if not p.exists()]
    if missing:
        raise SystemExit(f"Missing generated images ({len(missing)}); first={missing[:3]}")
    model = get_inception_model(device)
    ids = sorted(real_ids)
    real = [load_rgb(str(real_ids[i])) for i in ids]
    real_feat = get_inception_features(real, model, device)
    rng = np.random.RandomState(seed)
    ids18 = sorted(rng.choice(ids, size=18, replace=False).tolist())
    output = []
    for name, paths in variants.items():
        images = [load_rgb(str(paths[i])) for i in ids]
        fake_feat = get_inception_features(images, model, device)
        fid = compute_fid_psd(real_feat, fake_feat)
        kid, kid_std = compute_kid(real_feat, fake_feat, subset_size=100, num_subsets=50, seed=seed)
        id18_pos = [ids.index(i) for i in ids18]
        fid18 = compute_fid_psd(real_feat[id18_pos], fake_feat[id18_pos])
        kid18, kid18_std = compute_kid(real_feat[id18_pos], fake_feat[id18_pos], subset_size=18, num_subsets=50, seed=seed)
        output.extend([
            {"configuration": name, "metric": "FID", "value": fid, "metric_std": "", "n_real": 188, "n_generated": 188, "reference": "paired CUFS real sketches, 188 IDs", "feature_extractor": "ImageNet Inception V3, torchvision weights, 299x299 ImageNet normalization", "status": "new calculation; small-set uncertainty remains"},
            {"configuration": name, "metric": "KID", "value": kid, "metric_std": kid_std, "n_real": 188, "n_generated": 188, "reference": "paired CUFS real sketches, 188 IDs", "feature_extractor": "ImageNet Inception V3, polynomial kernel, 50 subsets of 100", "status": "new calculation; subset estimate"},
            {"configuration": name, "metric": "FID", "value": fid18, "metric_std": "", "n_real": 18, "n_generated": 18, "reference": "seed-42 matched CUFS subset, 18 IDs", "feature_extractor": "ImageNet Inception V3, torchvision weights, 299x299 ImageNet normalization", "status": "new calculation; highly unstable at n=18"},
            {"configuration": name, "metric": "KID", "value": kid18, "metric_std": kid18_std, "n_real": 18, "n_generated": 18, "reference": "seed-42 matched CUFS subset, 18 IDs", "feature_extractor": "ImageNet Inception V3, polynomial kernel, 50 subsets of 18", "status": "new calculation; subset estimate at n=18"},
        ])
    out = Path("revision/perceptual/perceptual_metrics.csv")
    fields = list(output[0])
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(output)
    Path("revision/perceptual/cufs_fid_kid_manifest.json").write_text(json.dumps({"seed": seed, "device": device, "paired_ids": ids, "subset18_ids": ids18, "model": "ImageNet Inception V3", "torch": torch.__version__, "fid": "symmetric positive-semidefinite eigendecomposition; tiny negative eigenvalues clipped to zero", "kid": "unbiased cubic polynomial-kernel MMD estimator as in src/evaluation.py", "real_sketch_dir": "eval_data/cufs_real_sketches", "generated_root": str(root)}, indent=2))
    for r in output: print(r["configuration"], r["n_real"], r["metric"], r["value"], r["metric_std"])


if __name__ == "__main__":
    main()
