#!/usr/bin/env python3
"""Revision-local CUFS PEP ablation with explicit per-image logging.

Run from repository root with the revision venv activated, e.g.:
  PYTHONPATH=src python revision/scripts/run_cufs_pep_ablation.py
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

from inference import load_rgb, photo_to_sketch
from models import load_generators
from pep_pipeline import apply_pep


CONFIGS = {
    "raw_generator": {"bilateral", "lab_hist_match", "guided_filter", "clahe", "unsharp", "poisson_blend", "gamma"},
    "full_pep": set(),
    "no_guided_filter": {"guided_filter"},
    "no_lab_hist_match": {"lab_hist_match"},
    "no_guided_or_lab_match": {"guided_filter", "lab_hist_match"},
    "leave_out_bilateral": {"bilateral"},
    "leave_out_clahe": {"clahe"},
    "leave_out_unsharp": {"unsharp"},
    "leave_out_poisson": {"poisson_blend"},
    "leave_out_gamma": {"gamma"},
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def gray(a):
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)


def edge_canny(a):
    return cv2.Canny(gray(a), 100, 200)


def edge_sobel(a):
    g = gray(a)
    x = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    y = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m = cv2.magnitude(x, y)
    return m / (float(m.max()) + 1e-6)


def scores(pred, ref, suffix):
    pg, rg = gray(pred), gray(ref)
    return {
        "ssim_" + suffix: float(structural_similarity(pg, rg, data_range=255)),
        "psnr_" + suffix: float(peak_signal_noise_ratio(rg, pg, data_range=255)),
        "mae_" + suffix: float(np.mean(np.abs(pg.astype(np.float32) - rg.astype(np.float32)))),
        "canny_ssim_" + suffix: float(structural_similarity(edge_canny(pred), edge_canny(ref), data_range=255)),
        "sobel_magnitude_ssim_" + suffix: float(structural_similarity(edge_sobel(pred), edge_sobel(ref), data_range=1.0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default="eval_data/cufs_real_photos")
    ap.add_argument("--sketches", default="eval_data/cufs_real_sketches")
    ap.add_argument("--checkpoint", default="checkpoints/best_modelA.pt")
    ap.add_argument("--output", default="revision/ablation/cufs_pep_ablation_results.csv")
    ap.add_argument("--images", default="revision/ablation/cufs_outputs")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    photo_by_id = {int(re.search(r"photo_(\d+)", p.name).group(1)): p for p in Path(args.photos).glob("*") if re.search(r"photo_(\d+)", p.name)}
    sketch_by_id = {int(re.search(r"sketch_(\d+)", p.name).group(1)): p for p in Path(args.sketches).glob("*") if re.search(r"sketch_(\d+)", p.name)}
    ids = sorted(photo_by_id.keys() & sketch_by_id.keys())
    if args.max_images:
        ids = ids[:args.max_images]
    if not ids:
        raise SystemExit("No paired CUFS photo/sketch IDs found")

    net_g_a, _ = load_generators(args.checkpoint, device)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_root = Path(args.images)
    image_root.mkdir(parents=True, exist_ok=True)
    columns = ["image_id", "photo_file", "sketch_file", "configuration", "canny_ssim_source", "sobel_magnitude_ssim_source", "psnr_source", "mae_source", "canny_ssim_ground_truth", "sobel_magnitude_ssim_ground_truth", "ssim_ground_truth", "psnr_ground_truth", "mae_ground_truth", "ssim_source", "lpips_alex", "landmark_distance", "landmark_coverage", "identity_similarity", "inference_error"]
    failures = []
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for i in ids:
            pf, sf = photo_by_id[i], sketch_by_id[i]
            try:
                photo = load_rgb(str(pf))
                target = load_rgb(str(sf))
                raw, _ = photo_to_sketch(photo, net_g_a, device, mode="static", skip_stages=set(CONFIGS["raw_generator"]))
                for name, skipped in CONFIGS.items():
                    if name == "raw_generator":
                        pred = raw
                    else:
                        pred = apply_pep(raw, photo, mode="static", skip_stages=skipped)
                    row = {"image_id": i, "photo_file": pf.name, "sketch_file": sf.name, "configuration": name, "lpips_alex": "computed separately by compute_cufs_lpips.py", "landmark_distance": "NA: MediaPipe/model asset unavailable", "landmark_coverage": "NA: MediaPipe/model asset unavailable", "identity_similarity": "NA: InsightFace/model asset unavailable", "inference_error": ""}
                    row.update(scores(pred, photo, "source"))
                    row.update(scores(pred, target, "ground_truth"))
                    writer.writerow(row)
                    if name in ("raw_generator", "full_pep", "no_guided_or_lab_match"):
                        case_dir = image_root / f"{i:04d}"
                        case_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(case_dir / f"{name}.png"), cv2.cvtColor(pred, cv2.COLOR_RGB2BGR))
                if i % 20 == 0:
                    f.flush()
                    print(f"processed {i:04d} ({len(ids)} paired IDs total)", flush=True)
            except Exception as exc:
                failures.append({"image_id": i, "photo": pf.name, "sketch": sf.name, "error": repr(exc)})
                writer.writerow({"image_id": i, "photo_file": pf.name, "sketch_file": sf.name, "configuration": "ALL", "inference_error": repr(exc)})

    manifest = {
        "experiment_id": "cufs_pep_ablation_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "date_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed, "device": device,
        "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "opencv": cv2.__version__,
        "checkpoint": args.checkpoint, "checkpoint_sha256": sha256(args.checkpoint),
        "paired_sample_count": len(ids), "sample_ids": ids, "preprocessing": "RGB decode; cubic resize to 256x256 through src.inference.load_rgb",
        "edge_metrics": "Canny 100/200 maps; Sobel magnitude normalized per image to [0,1]",
        "configs_skip_stages": {k: sorted(v) for k, v in CONFIGS.items()}, "failures": failures,
        "output_csv": str(output_path), "image_output_dir": str(image_root),
        "lpips": "not run: pretrained LPIPS weights/model not configured", "landmark_identity": "not run: MediaPipe/InsightFace assets unavailable",
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print("saved", output_path, "manifest", manifest_path, "failures", len(failures), flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} inference failures; see manifest")


if __name__ == "__main__":
    main()
