#!/usr/bin/env python3
"""Deterministic perturbation study on a seeded FFHQ subset."""
import argparse
import csv
import hashlib
import json
import platform
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity

from inference import load_rgb, photo_to_sketch
from models import load_generators


def gray(x): return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)


def canny(x): return cv2.Canny(gray(x), 100, 200)


def transforms(x, rng):
    result = {"clean": x.copy()}
    for sigma in (10, 25):
        noise = rng.normal(0, sigma, x.shape).astype(np.float32)
        result[f"gaussian_noise_std_{sigma}"] = np.clip(x.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    result["low_light_gamma_1p7"] = np.clip((x.astype(np.float32) / 255.0) ** 1.7 * 255, 0, 255).astype(np.uint8)
    for q in (30, 60):
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        if not ok: raise RuntimeError(f"JPEG encoding failed at quality {q}")
        result[f"jpeg_quality_{q}"] = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    result["brightness_1p2"] = np.clip(x.astype(np.float32) * 1.2, 0, 255).astype(np.uint8)
    mean = x.mean(axis=(0, 1), keepdims=True)
    result["contrast_1p2"] = np.clip((x.astype(np.float32) - mean) * 1.2 + mean, 0, 255).astype(np.uint8)
    result["gaussian_blur_5x5_sigma1"] = cv2.GaussianBlur(x, (5, 5), 1.0)
    return result


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default="eval_data/ffhq_test")
    ap.add_argument("--checkpoint", default="checkpoints/best_modelA.pt")
    ap.add_argument("--output", default="revision/robustness/robustness_results.csv")
    ap.add_argument("--max-images", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(Path(args.photos).glob("*.png"))
    rng_select = np.random.default_rng(args.seed)
    files = sorted(rng_select.choice(files, min(args.max_images, len(files)), replace=False), key=lambda p: p.name)
    net, _ = load_generators(args.checkpoint, device)
    input_dir = Path("revision/robustness/transformed")
    output_dir = Path("revision/robustness/generated")
    input_dir.mkdir(parents=True, exist_ok=True); output_dir.mkdir(parents=True, exist_ok=True)
    rows, failures = [], []
    for idx, path in enumerate(files):
        src = load_rgb(str(path))
        perturb = transforms(src, np.random.default_rng(args.seed + idx))
        clean_raw = None
        for label, inp in perturb.items():
            try:
                inext = ".jpg" if label.startswith("jpeg_") else ".png"
                cv2.imwrite(str(input_dir / f"{label}_{path.stem}{inext}"), cv2.cvtColor(inp, cv2.COLOR_RGB2BGR))
                raw, _ = photo_to_sketch(inp, net, device, mode="static", skip_stages={"bilateral", "lab_hist_match", "guided_filter", "clahe", "unsharp", "poisson_blend", "gamma"})
                cv2.imwrite(str(output_dir / f"{label}_{path.stem}.png"), cv2.cvtColor(raw, cv2.COLOR_RGB2BGR))
                if label == "clean": clean_raw = raw
                d = {"transformation": label, "image_id": path.name, "n": len(files), "input_resolution": "256x256", "source_canny_ssim": float(structural_similarity(canny(inp), canny(raw), data_range=255)), "source_sobel_magnitude_ssim": float(structural_similarity(sobel(inp), sobel(raw), data_range=1.0)), "output_ssim_vs_clean": "", "landmark_consistency": "NA: face landmark model unavailable", "identity_preservation": "NA: face recognition model unavailable", "failure": ""}
                rows.append(d)
            except Exception as exc:
                failures.append({"image": path.name, "transformation": label, "error": repr(exc)})
                rows.append({"transformation": label, "image_id": path.name, "n": len(files), "failure": repr(exc)})
        if clean_raw is not None:
            for d in rows[-len(perturb):]:
                inp_out = cv2.imread(str(output_dir / f"{d['transformation']}_{path.stem}.png"))
                if inp_out is not None:
                    inp_out = cv2.cvtColor(inp_out, cv2.COLOR_BGR2RGB)
                    d["output_ssim_vs_clean"] = float(structural_similarity(gray(clean_raw), gray(inp_out), data_range=255))
        if (idx + 1) % 5 == 0: print(f"processed {idx + 1}/{len(files)} source images", flush=True)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["transformation", "image_id", "n", "input_resolution", "source_canny_ssim", "source_sobel_magnitude_ssim", "output_ssim_vs_clean", "landmark_consistency", "identity_preservation", "failure"]
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    manifest = {"experiment_id": "ffhq_robustness_seed42", "seed": args.seed, "selected_ids": [p.name for p in files], "device": device, "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "opencv": cv2.__version__, "checkpoint": args.checkpoint, "checkpoint_sha256": sha(args.checkpoint), "model_output": "raw generator output; no PEP", "transforms": ["Gaussian noise std 10, 25", "low-light gamma 1.7", "JPEG quality 30, 60", "brightness x1.2", "contrast x1.2", "Gaussian blur 5x5 sigma 1"], "sample_count": len(files), "failures": failures, "output_csv": str(out), "transformed_inputs": str(input_dir), "generated_outputs": str(output_dir)}
    Path("revision/robustness/robustness_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("saved", out, "failures", len(failures))
    if failures: raise SystemExit(f"{len(failures)} inference failures")


def sobel(x):
    g=gray(x); sx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3); sy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3); m=cv2.magnitude(sx,sy); return m/(float(m.max())+1e-6)


if __name__ == "__main__": main()
