"""
Decomposes Gaussian SSIM into its three multiplicative components
(luminance, contrast, structure) to see which term PEP is losing on.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from evaluate import build_matched_pairs
from inference import load_rgb, photo_to_sketch
from models import load_generators
import torch

def ssim_components(x, y, sigma=1.5, data_range=255):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    C3 = C2 / 2

    mu_x = gaussian_filter(x, sigma)
    mu_y = gaussian_filter(y, sigma)
    var_x = gaussian_filter(x * x, sigma) - mu_x ** 2
    var_y = gaussian_filter(y * y, sigma) - mu_y ** 2
    cov_xy = gaussian_filter(x * y, sigma) - mu_x * mu_y

    var_x = np.clip(var_x, 0, None)
    var_y = np.clip(var_y, 0, None)
    std_x, std_y = np.sqrt(var_x), np.sqrt(var_y)

    l = (2 * mu_x * mu_y + C1) / (mu_x**2 + mu_y**2 + C1)
    c = (2 * std_x * std_y + C2) / (var_x + var_y + C2)
    s = (cov_xy + C3) / (std_x * std_y + C3)

    return l.mean(), c.mean(), s.mean()

def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
netG_A, _ = load_generators('../checkpoints/best_model.pt', device=device)
pairs = build_matched_pairs('../samples/testA', '../samples/testB')

raw_l, raw_c, raw_s = [], [], []
pep_l, pep_c, pep_s = [], [], []

# also track raw variance (texture amount) vs gt, and pep variance vs gt
raw_std, pep_std, gt_std = [], [], []

for pf, sf in pairs:
    photo = load_rgb(f'../samples/testA/{pf}')
    gt = load_rgb(f'../samples/testB/{sf}')
    raw, pep = photo_to_sketch(photo, netG_A, device, mode='static')

    gt_g = gray(gt)
    raw_g = gray(raw)
    pep_g = gray(pep)

    l, c, s = ssim_components(raw_g, gt_g)
    raw_l.append(l); raw_c.append(c); raw_s.append(s)
    l, c, s = ssim_components(pep_g, gt_g)
    pep_l.append(l); pep_c.append(c); pep_s.append(s)

    raw_std.append(raw_g.std())
    pep_std.append(pep_g.std())
    gt_std.append(gt_g.std())

    print(f"{sf:25s} std: raw={raw_g.std():5.1f}  pep={pep_g.std():5.1f}  gt={gt_g.std():5.1f}")

print(f"\n{'Component':10s} {'Raw':>8s} {'PEP':>8s} {'Delta':>8s}")
for name, r, p in [("Luminance", raw_l, pep_l), ("Contrast", raw_c, pep_c), ("Structure", raw_s, pep_s)]:
    rm, pm = np.mean(r), np.mean(p)
    print(f"{name:10s} {rm:8.4f} {pm:8.4f} {pm-rm:+8.4f}")

print(f"\nMean grayscale std -> raw={np.mean(raw_std):.1f}  pep={np.mean(pep_std):.1f}  gt={np.mean(gt_std):.1f}")
print("(if pep std is closer to 0 relative to gt than raw is, PEP is over-smoothing texture the metric rewards)")
