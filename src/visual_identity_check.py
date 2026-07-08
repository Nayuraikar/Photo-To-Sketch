"""
visual_identity_check.py
-------------------------
Generates sketch | reconstruction | ground_truth grids for your ffhq_test
eval set, with the identity cosine similarity printed on each row, sorted
from WORST identity score to best -- so you can visually inspect exactly
the cases the metric is flagging as low, and judge for yourself whether
they're actually different people or a metric/pipeline issue.
"""
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

# ---------------------------------------------------------------------------
# EDIT THESE FOUR PATHS to match your setup
# ---------------------------------------------------------------------------
EVAL_DATA_DIR   = "../eval_data/ffhq_test"          # EDIT: same dir evaluation.py used
GA_CKPT         = "../checkpoints/best_modelA.pt"             # EDIT: your G_A checkpoint
GB_CKPT         = "../checkpoints/best_modelB.pt"    # EDIT: whichever G_B checkpoint evaluation.py used
OUT_DIR         = "../results/visual_identity_check"

N_TO_SHOW = 20          # how many worst-scoring rows to save as images
IMG_SIZE  = 256
device = "cuda" if torch.cuda.is_available() else "cpu"
NORMALIZE = transforms.Normalize([0.5]*3, [0.5]*3)
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Model (same architecture as your other scripts, needed to load checkpoints)
# ---------------------------------------------------------------------------
class ResnetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3), nn.InstanceNorm2d(dim), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3), nn.InstanceNorm2d(dim),
        )
    def forward(self, x):
        return x + self.block(x)

class EPIResnetGenerator(nn.Module):
    def __init__(self, input_nc=3, output_nc=3, edge_nc=3, ngf=64, n_blocks=9):
        super().__init__()
        self.enc_in = nn.Sequential(
            nn.ReflectionPad2d(3), nn.Conv2d(input_nc + edge_nc, ngf, 7),
            nn.InstanceNorm2d(ngf), nn.ReLU(True))
        self.down = nn.Sequential(
            nn.Conv2d(ngf, ngf*2, 3, stride=2, padding=1), nn.InstanceNorm2d(ngf*2), nn.ReLU(True),
            nn.Conv2d(ngf*2, ngf*4, 3, stride=2, padding=1), nn.InstanceNorm2d(ngf*4), nn.ReLU(True))
        self.res_blocks = nn.Sequential(*[ResnetBlock(ngf*4) for _ in range(n_blocks)])
        self.up = nn.Sequential(
            nn.ConvTranspose2d(ngf*4, ngf*2, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf*2), nn.ReLU(True),
            nn.ConvTranspose2d(ngf*2, ngf, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf), nn.ReLU(True))
        self.dec_out = nn.Sequential(
            nn.ReflectionPad2d(3), nn.Conv2d(ngf + edge_nc, output_nc, 7), nn.Tanh())
    def forward(self, x, edges):
        h = self.enc_in(torch.cat([x, edges], dim=1))
        h = self.down(h)
        h = self.res_blocks(h)
        h = self.up(h)
        return self.dec_out(torch.cat([h, edges], dim=1))

def load_generator(path, key):
    net = EPIResnetGenerator().to(device)
    ck = torch.load(path, map_location=device)
    net.load_state_dict(ck[key])
    net.eval()
    return net

def compute_edge_priors(img_rgb_uint8):
    gray = cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2GRAY)
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel = cv2.magnitude(sx, sy); sobel = sobel / (sobel.max() + 1e-6)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)); lap = lap / (lap.max() + 1e-6)
    canny = cv2.Canny(gray, 100, 200).astype(np.float32) / 255.0
    return torch.from_numpy(np.stack([sobel, lap, canny], axis=0)).float()

def load_rgb(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)

@torch.no_grad()
def photo_to_sketch(photo_rgb, netG_A):
    edges = compute_edge_priors(photo_rgb)
    t = NORMALIZE(torch.from_numpy(photo_rgb).permute(2, 0, 1).float() / 255.0)
    out = netG_A(t.unsqueeze(0).to(device), edges.unsqueeze(0).to(device))
    out = ((out.squeeze(0).cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    return out.transpose(1, 2, 0)

@torch.no_grad()
def sketch_to_photo(sketch_rgb, netG_B):
    edges = compute_edge_priors(sketch_rgb)
    t = NORMALIZE(torch.from_numpy(sketch_rgb).permute(2, 0, 1).float() / 255.0)
    out = netG_B(t.unsqueeze(0).to(device), edges.unsqueeze(0).to(device))
    out = ((out.squeeze(0).cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    return out.transpose(1, 2, 0)


# ---------------------------------------------------------------------------
# Identity embedding -- InsightFace ArcFace (pip install insightface onnxruntime)
# If evaluation.py used a different embedder, swap this block to match it,
# or your identity numbers here won't line up with the CSV's.
# ---------------------------------------------------------------------------
from insightface.app import FaceAnalysis
face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(256, 256))

def get_embedding(img_rgb):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    faces = face_app.get(img_bgr)
    if not faces:
        return None
    return faces[0].normed_embedding

def cosine_sim(a, b):
    if a is None or b is None:
        return None
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ---------------------------------------------------------------------------
# Main: run over ffhq_test, score, sort worst-first, save visual rows
# ---------------------------------------------------------------------------
def save_row(path, imgs, labels, score):
    h = imgs[0].shape[0]
    pad = 30
    canvas = np.ones((h + pad, sum(im.shape[1] for im in imgs), 3), dtype=np.uint8) * 255
    x = 0
    for im, lab in zip(imgs, labels):
        canvas[pad:, x:x + im.shape[1]] = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        cv2.putText(canvas, lab, (x + 5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        x += im.shape[1]
    cv2.putText(canvas, f"identity_sim={score:.3f}" if score is not None else "identity_sim=N/A",
                (10, h + pad - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.imwrite(path, canvas)

def main():
    netG_A = load_generator(GA_CKPT, "G_A")
    netG_B = load_generator(GB_CKPT, "G_B")

    files = sorted(f for f in os.listdir(EVAL_DATA_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    print(f"Found {len(files)} images in {EVAL_DATA_DIR}")

    results = []
    for i, fname in enumerate(files):
        photo = load_rgb(os.path.join(EVAL_DATA_DIR, fname))
        sketch = photo_to_sketch(photo, netG_A)
        recon = sketch_to_photo(sketch, netG_B)

        emb_gt = get_embedding(photo)
        emb_recon = get_embedding(recon)
        sim = cosine_sim(emb_gt, emb_recon)

        results.append((fname, photo, sketch, recon, sim))
        if i % 25 == 0:
            print(f"  {i}/{len(files)} done")

    # sort worst-first (None treated as worst, since it means face detection failed)
    results.sort(key=lambda r: (r[4] is None, r[4] if r[4] is not None else -999))

    print(f"\nSaving {N_TO_SHOW} worst-scoring rows to {OUT_DIR}")
    for rank, (fname, photo, sketch, recon, sim) in enumerate(results[:N_TO_SHOW]):
        out_path = os.path.join(OUT_DIR, f"worst_{rank:02d}_{fname}")
        save_row(out_path, [sketch, recon, photo], ["sketch", "reconstruction", "ground_truth"], sim)
        print(f"  [{rank}] {fname}  sim={sim}")

    sims = [r[4] for r in results if r[4] is not None]
    n_failed = sum(1 for r in results if r[4] is None)
    print(f"\nFace detection failed on {n_failed}/{len(results)} images (these can't be scored)")
    print(f"Of the scored ones: mean={np.mean(sims):.3f}  min={np.min(sims):.3f}  max={np.max(sims):.3f}")

if __name__ == "__main__":
    main()