import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from evaluate import build_matched_pairs, compute_ssim
from inference import load_rgb, photo_to_sketch
from models import load_generators
import torch

def compute_ssim_gray(pred, gt):
    pred_g = cv2.cvtColor(pred, cv2.COLOR_RGB2GRAY)
    gt_g = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY)
    return ssim(pred_g, gt_g, gaussian_weights=True, sigma=1.5,
                use_sample_covariance=False, data_range=255)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
netG_A, _ = load_generators('../checkpoints/best_model.pt', device=device)
pairs = build_matched_pairs('../samples/testA', '../samples/testB')

raw_rgb_scores, pep_rgb_scores = [], []
raw_gray_scores, pep_gray_scores = [], []

for pf, sf in pairs:
    photo = load_rgb(f'../samples/testA/{pf}')
    gt = load_rgb(f'../samples/testB/{sf}')
    raw, pep = photo_to_sketch(photo, netG_A, device, mode='static')

    raw_rgb_scores.append(compute_ssim(raw, gt))
    pep_rgb_scores.append(compute_ssim(pep, gt))
    raw_gray_scores.append(compute_ssim_gray(raw, gt))
    pep_gray_scores.append(compute_ssim_gray(pep, gt))

    r, g, b = gt[:,:,0].astype(float), gt[:,:,1].astype(float), gt[:,:,2].astype(float)
    chroma = np.mean(np.abs(r-g) + np.abs(g-b) + np.abs(r-b))
    print(f"{sf:25s} GT chroma={chroma:6.2f}  (near 0 = effectively grayscale)")

print(f"\nRGB SSIM   -> raw={np.mean(raw_rgb_scores):.4f}  pep={np.mean(pep_rgb_scores):.4f}")
print(f"Gray SSIM  -> raw={np.mean(raw_gray_scores):.4f}  pep={np.mean(pep_gray_scores):.4f}")
