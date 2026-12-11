#!/usr/bin/env python3
"""Summarize paired CUFS PEP ablations and create revision-only figures."""
import csv
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import wilcoxon

ROOT = Path("revision/ablation")
INPUT = ROOT / "cufs_pep_ablation_results.csv"
DETAIL = ROOT / "pep_ablation_results.csv"
STATS = ROOT / "pep_ablation_stats.csv"
PLOT_DIR = ROOT / "pep_ablation_plots"
VIS = Path("revision/visuals")
RAW_ROOT = ROOT / "cufs_outputs"
PHOTO_ROOT = Path("eval_data/cufs_real_photos")
SKETCH_ROOT = Path("eval_data/cufs_real_sketches")


def bootstrap_ci(x, rng, n=10000):
    x = np.asarray(x, dtype=float)
    means = np.mean(rng.choice(x, (n, len(x)), replace=True), axis=1)
    return np.quantile(means, [0.025, 0.975])


def paired_test(x, y, rng):
    d = np.asarray(y, dtype=float) - np.asarray(x, dtype=float)
    p_w = float(wilcoxon(d, alternative="two-sided", method="auto").pvalue)
    signs = rng.choice([-1.0, 1.0], size=(50000, len(d)))
    p_perm = float((np.count_nonzero(np.abs((signs * d).mean(axis=1)) >= abs(d.mean())) + 1) / 50001)
    boot = np.mean(rng.choice(d, (10000, len(d)), replace=True), axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    sd = float(d.std(ddof=1))
    return {"n": len(d), "mean_paired_difference": float(d.mean()), "median_paired_difference": float(np.median(d)),
            "sd_paired_difference": sd, "paired_cohens_dz": float(d.mean() / sd) if sd else 0.0,
            "wilcoxon_p": p_w, "permutation_p": p_perm, "bootstrap_95ci_low": float(lo), "bootstrap_95ci_high": float(hi)}


def holm(pvals):
    pvals = np.asarray(pvals)
    order = np.argsort(pvals)
    out = np.empty_like(pvals, dtype=float)
    running = 0.0
    m = len(pvals)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        out[idx] = min(1.0, running)
    return out


def load_rgb(path):
    return Image.open(path).convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)


def main():
    rows = list(csv.DictReader(INPUT.open()))
    groups = defaultdict(dict)
    for r in rows:
        groups[r["configuration"]][int(r["image_id"])] = r
    ids = sorted(groups["raw_generator"])
    configs = list(groups)
    metric_cols = ["ssim_ground_truth", "canny_ssim_source"]
    records = []
    rng = np.random.default_rng(42)
    for metric in metric_cols:
        base = [float(groups["raw_generator"][i][metric]) for i in ids]
        for config in configs:
            if config == "raw_generator":
                continue
            target = [float(groups[config][i][metric]) for i in ids]
            stat = paired_test(base, target, rng)
            stat.update({"metric": metric, "configuration_vs_raw": config})
            records.append(stat)
    for metric in metric_cols:
        subset = [r for r in records if r["metric"] == metric]
        adjusted = holm([r["wilcoxon_p"] for r in subset])
        for r, p in zip(subset, adjusted):
            r["holm_p_across_configurations_and_metrics"] = float(p)
    fields = ["metric", "configuration_vs_raw", "n", "mean_paired_difference", "median_paired_difference", "sd_paired_difference", "paired_cohens_dz", "wilcoxon_p", "permutation_p", "bootstrap_95ci_low", "bootstrap_95ci_high", "holm_p_across_configurations_and_metrics"]
    with STATS.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(records)
    shutil.copyfile(INPUT, DETAIL)

    means, cis = {}, {}
    for config in configs:
        means[config], cis[config] = [], []
        for metric in metric_cols:
            vals = np.array([float(groups[config][i][metric]) for i in ids])
            means[config].append(float(vals.mean()))
            cis[config].append(bootstrap_ci(vals, rng))
    labels = [c.replace("_", "\n") for c in configs]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    titles = ["SSIM against paired CUFS sketch", "Canny EdgeSSIM against source photo"]
    for j, ax in enumerate(axes):
        vals = [means[c][j] for c in configs]
        low = [vals[k] - cis[c][j][0] for k, c in enumerate(configs)]
        high = [cis[c][j][1] - vals[k] for k, c in enumerate(configs)]
        ax.bar(np.arange(len(configs)), vals, color=["#607d8b" if c == "raw_generator" else "#3a7d6d" for c in configs])
        ax.errorbar(np.arange(len(configs)), vals, yerr=[low, high], fmt="none", ecolor="#202020", capsize=3)
        ax.set_xticks(np.arange(len(configs)), labels, rotation=0, fontsize=8)
        ax.set_ylabel("Mean (95% bootstrap CI)")
        ax.set_title(titles[j])
        ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"Paired PEP ablation on {len(ids)} filename-matched CUFS pairs")
    fig.tight_layout()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_DIR / "cufs_pep_ablation_metrics.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    full = groups["full_pep"]
    raw = groups["raw_generator"]
    ordered = sorted(ids, key=lambda i: float(full[i]["ssim_ground_truth"]))
    delta_ordered = sorted(ids, key=lambda i: float(full[i]["ssim_ground_truth"]) - float(raw[i]["ssim_ground_truth"]))
    median_id = ordered[len(ordered) // 2]
    picks = {
        "best_ground_truth_ssim": ordered[-1], "median_ground_truth_ssim": median_id,
        "worst_ground_truth_ssim": ordered[0], "largest_pep_gain": delta_ordered[-1],
        "largest_pep_drop": delta_ordered[0],
        "source_metric_high_gt_metric_low": min(ids, key=lambda i: float(full[i]["ssim_ground_truth"]) - float(full[i]["canny_ssim_source"])),
    }
    VIS.mkdir(parents=True, exist_ok=True)
    (VIS / "representative_cases").mkdir(exist_ok=True)
    (VIS / "failure_cases").mkdir(exist_ok=True)
    panel_names = ["Source photo", "Raw generator", "Full PEP", "No guided + LAB match", "Paired CUFS sketch", "Full PEP Canny", "GT Canny", "Full PEP Sobel", "GT Sobel"]
    rows_img = []
    for criterion, image_id in picks.items():
        base_dir = RAW_ROOT / f"{image_id:04d}"
        photo_name = f"cufs_photo_{image_id:04d}.jpg"
        sketch_name = f"cufs_sketch_{image_id:04d}.jpg"
        ims = [load_rgb(PHOTO_ROOT / photo_name), load_rgb(base_dir / "raw_generator.png"), load_rgb(base_dir / "full_pep.png"), load_rgb(base_dir / "no_guided_or_lab_match.png"), load_rgb(SKETCH_ROOT / sketch_name)]
        canny_full = Image.fromarray(cv2_canny(np.asarray(ims[2])))
        canny_gt = Image.fromarray(cv2_canny(np.asarray(ims[4])))
        ims.extend([canny_full.convert("RGB"), canny_gt.convert("RGB"), sobel_display(np.asarray(ims[2])), sobel_display(np.asarray(ims[4]))])
        detail = f"{criterion}; id={image_id}; GT-SSIM={float(full[image_id]['ssim_ground_truth']):.3f}; source Canny={float(full[image_id]['canny_ssim_source']):.3f}"
        rows_img.append((detail, ims))
        target_dir = VIS / ("representative_cases" if criterion in ("best_ground_truth_ssim", "median_ground_truth_ssim", "largest_pep_gain") else "failure_cases")
        canvas = Image.new("RGB", (7 * 256, 290), "white"); draw = ImageDraw.Draw(canvas)
        for j, (im, label) in enumerate(zip(ims, panel_names)):
            canvas.paste(im, (j * 256, 26)); draw.text((j * 256 + 4, 5), label, fill="black")
        canvas.save(target_dir / f"{image_id:04d}_{criterion}.png")
    grid = Image.new("RGB", (7 * 256, len(rows_img) * 290), "white")
    draw = ImageDraw.Draw(grid)
    for i, (detail, ims) in enumerate(rows_img):
        y = i * 290
        for j, im in enumerate(ims):
            grid.paste(im, (j * 256, y + 28))
            draw.text((j * 256 + 4, y + 5), panel_names[j], fill="black")
        draw.text((4, y + 270), detail, fill="black")
    VIS.joinpath("comparison_grid.png").parent.mkdir(parents=True, exist_ok=True)
    grid.save(VIS / "comparison_grid.png")
    metric_vis = Path("revision/metrics/edge_metric_visualizations")
    metric_vis.mkdir(parents=True, exist_ok=True)
    grid.save(metric_vis / "canny_and_sobel_comparison.png")
    index = ["# Visual results index", "", "The grid compares photo, raw generator, full PEP, PEP without the two photo-reference stages, paired CUFS sketch, and Canny maps. Cases were selected by paired metrics, not visual preference:", ""]
    index += [f"- {k}: CUFS ID {v:04d}; full-PEP ground-truth SSIM {float(full[v]['ssim_ground_truth']):.4f}; source-photo Canny SSIM {float(full[v]['canny_ssim_source']):.4f}." for k, v in picks.items()]
    index += ["", "The average case is the median full-PEP SSIM. Landmark/identity failures cannot be selected because those models/assets were unavailable. These examples are objective metric-ranked cases, not a human realism study."]
    (VIS / "visual_results_index.md").write_text("\n".join(index) + "\n")
    print("samples", len(ids), "configs", len(configs), "stats", STATS, "plot", PLOT_DIR / "cufs_pep_ablation_metrics.png", "grid", VIS / "comparison_grid.png")
    print("picked", picks)


def cv2_canny(rgb):
    import cv2
    return cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 100, 200)


def sobel_display(rgb):
    import cv2
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(sx, sy)
    return Image.fromarray((mag / (float(mag.max()) + 1e-6) * 255).astype(np.uint8)).convert("RGB")


if __name__ == "__main__":
    main()
