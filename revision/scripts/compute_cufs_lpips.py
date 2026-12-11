#!/usr/bin/env python3
"""Paired CUFS LPIPS for raw/full/no-photo-reference generated sketches."""
import csv
import hashlib
import json
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image


def tensor(path):
    im = Image.open(path).convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
    a = np.asarray(im).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(a).permute(2, 0, 1)


def main():
    device = "cpu"
    ids = sorted(int(p.stem.rsplit("_", 1)[1]) for p in Path("eval_data/cufs_real_sketches").glob("*.jpg"))
    model = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    rows = []
    with torch.no_grad():
        for i in ids:
            gt = tensor(f"eval_data/cufs_real_sketches/cufs_sketch_{i:04d}.jpg").unsqueeze(0).to(device)
            for config in ("raw_generator", "full_pep", "no_guided_or_lab_match"):
                pred = tensor(f"revision/ablation/cufs_outputs/{i:04d}/{config}.png").unsqueeze(0).to(device)
                val = float(model(pred, gt).item())
                rows.append({"image_id": i, "configuration": config, "lpips_alex": val, "reference": "filename-ID matched CUFS sketch", "n": len(ids)})
            if i % 25 == 0:
                print("LPIPS processed ID", i, flush=True)
    out = Path("revision/perceptual/lpips_per_image.csv")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = []
    for config in ("raw_generator", "full_pep", "no_guided_or_lab_match"):
        vals = [r["lpips_alex"] for r in rows if r["configuration"] == config]
        summary.append({"configuration": config, "metric": "LPIPS-Alex", "value": float(np.mean(vals)), "metric_std": float(np.std(vals, ddof=1)), "n_real": len(ids), "n_generated": len(ids), "reference": "paired CUFS real sketches", "feature_extractor": "LPIPS 0.1 AlexNet, pretrained", "status": "new paired calculation"})
    out_summary = Path("revision/perceptual/lpips_summary.csv")
    with out_summary.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    Path("revision/perceptual/lpips_manifest.json").write_text(json.dumps({"device": device, "samples": len(ids), "ids": ids, "metric": "LPIPS 0.1 AlexNet; RGB resized 256x256; inputs in [-1,1]", "torch": torch.__version__, "lpips": lpips.__version__ if hasattr(lpips, "__version__") else "0.1.4"}, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
