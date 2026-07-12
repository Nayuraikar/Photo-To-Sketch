"""
Full inference pipeline, CLI usage:

  python inference.py --input photo.jpg --output sketch.png --mode static
  python inference.py --input sketch.png --output photo.png --mode static --reverse
  python inference.py --input photo.jpg --output sketch.png --mode static --clahe-clip-limit 2.5

Requires checkpoint files (downloaded from Kaggle):
  --checkpoint-a  -> photo-to-sketch generator (netG_A), default checkpoints/best_modelA.pt
  --checkpoint-b  -> sketch-to-photo generator (netG_B), default checkpoints/best_modelB.pt

NOTE: photo_to_sketch() still uses pep_pipeline.apply_pep() (the forward-tuned
7-stage PEP), unchanged.

sketch_to_photo() NO LONGER uses reconstruction_post.py. That module has been
removed. sketch_to_photo() now returns the raw netG_B output directly, with no
post-processing applied — the pre-generator darken/denoise steps (per
disclosure Module 4) are still applied, since those happen before the
generator runs, not after.
"""
import argparse
import os
import cv2
import numpy as np
import torch
from torchvision import transforms

from models import load_generators
from edge_priors import compute_edge_priors
from webapp_pep_pipeline import apply_pep

IMG_SIZE = 256
NORMALIZE = transforms.Normalize([0.5] * 3, [0.5] * 3)


def load_rgb(path, size=IMG_SIZE):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
    return img


def _compute_edges(gray: np.ndarray, canny_th=(100, 200)) -> torch.Tensor:
    # 1) Sobel X, Y
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel = cv2.magnitude(sx, sy)
    sobel = sobel / (sobel.max() + 1e-6)
    
    # 2) Laplacian
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    lap = lap / (lap.max() + 1e-6)
    
    # 3) Canny
    canny = cv2.Canny(gray, canny_th[0], canny_th[1]).astype(np.float32) / 255.0
    
    stacked = np.stack([sobel, lap, canny], axis=0)
    return torch.from_numpy(stacked).float()


def to_tensor(img_rgb_uint8, device):
    t = torch.from_numpy(img_rgb_uint8).permute(2, 0, 1).float() / 255.0
    t = NORMALIZE(t)
    return t.unsqueeze(0).to(device)


def tensor_to_rgb(t):
    arr = ((t.squeeze(0).cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    return arr.transpose(1, 2, 0)


@torch.no_grad()
def photo_to_sketch(photo_rgb, netG_A, device, mode="static", skip_stages=None, clahe_clip_limit=None, canny_th=(100, 200)):
    """
    1) Extracts edges
    2) Runs Generator A -> raw sketch
    3) Runs PEP -> final sketch
    Returns (raw_sketch_rgb, final_sketch_rgb)
    """
    gray = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2GRAY)
    edges = _compute_edges(gray, canny_th=canny_th).unsqueeze(0).to(device)
    photo_t = to_tensor(photo_rgb, device)
    with torch.no_grad():
        raw_fake = netG_A(photo_t, edges)
    raw_sketch_rgb = tensor_to_rgb(raw_fake)

    final_sketch = apply_pep(
        raw_sketch_rgb,
        photo_rgb,
        mode=mode,
        skip_stages=skip_stages,
        clahe_clip_override=clahe_clip_limit,
    )
    return raw_sketch_rgb, final_sketch



def sketch_to_photo(sketch_rgb, netG_B, device, mode="static", darken_factor=0.7,
                     denoise_h=10, denoise_hcolor=10, skip_denoise=False):
    """
    Convert sketch to photo using CycleGAN. No post-processing — returns the
    raw netG_B output directly (reconstruction_post.py removed).

    Args:
        sketch_rgb: RGB sketch as numpy array (H, W, 3)
        netG_B: Generator network (sketch -> photo)
        device: torch device
        mode: kept for API compatibility; unused now that post-process is gone
        darken_factor: pre-processing darkening (default 0.7). DIAGNOSTIC: set to 1.0
            to disable darkening entirely.
        denoise_h / denoise_hcolor: strength params for fastNlMeansDenoisingColored.
        skip_denoise: if True, skip the NLM denoise step entirely (diagnostic).

    Returns:
        (raw_photo_rgb, raw_photo_rgb) — both identical now, kept as a tuple
        for compatibility with callers expecting (raw, final).
    """
    # Pre-processing per disclosure Module 4: darken, then Non-Local Means denoise
    darkened = (sketch_rgb.astype(np.float32) * darken_factor).clip(0, 255).astype(np.uint8)
    if skip_denoise:
        denoised = darkened
    else:
        denoised = cv2.fastNlMeansDenoisingColored(darkened, None, denoise_h, denoise_hcolor, 7, 21)

    edges = compute_edge_priors(denoised).unsqueeze(0).to(device)
    sketch_t = to_tensor(denoised, device)
    with torch.no_grad():
        raw_fake = netG_B(sketch_t, edges)
    raw_photo_rgb = tensor_to_rgb(raw_fake)
    return raw_photo_rgb, raw_photo_rgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint-a", default="../checkpoints/best_modelA.pt",
                        help="Checkpoint for photo-to-sketch generator (netG_A).")
    parser.add_argument("--checkpoint-b", default="../checkpoints/best_modelB.pt",
                        help="Checkpoint for sketch-to-photo generator (netG_B).")
    parser.add_argument("--mode", default="static", choices=["static", "video", "live"])
    parser.add_argument("--reverse", action="store_true", help="Sketch -> Photo instead of Photo -> Sketch")
    parser.add_argument("--save-raw", default=None, help="Optional path to also save the pre-processing raw output")
    parser.add_argument("--clahe-clip-limit", type=float, default=None,
                        help="Optional override for CLAHE clip limit, forward direction only.")
    parser.add_argument("--darken-factor", type=float, default=0.7,
                        help="Reverse direction only, DIAGNOSTIC: pre-generator darkening "
                             "multiplier. Try 1.0 to disable darkening.")
    parser.add_argument("--denoise-h", type=float, default=10,
                        help="Reverse direction only, DIAGNOSTIC: luminance denoise strength.")
    parser.add_argument("--denoise-hcolor", type=float, default=10,
                        help="Reverse direction only, DIAGNOSTIC: color denoise strength.")
    parser.add_argument("--skip-denoise", action="store_true",
                        help="Reverse direction only, DIAGNOSTIC: skip NLM denoise entirely.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    input_rgb = load_rgb(args.input)

    if args.reverse:
        # sketch -> photo: use the B checkpoint, take netG_B from it
        _, netG_B = load_generators(args.checkpoint_b, device=device)
        raw, final = sketch_to_photo(input_rgb, netG_B, device, mode=args.mode,
                                      darken_factor=args.darken_factor,
                                      denoise_h=args.denoise_h,
                                      denoise_hcolor=args.denoise_hcolor,
                                      skip_denoise=args.skip_denoise)
    else:
        # photo -> sketch: use the A checkpoint, take netG_A from it
        netG_A, _ = load_generators(args.checkpoint_a, device=device)
        raw, final = photo_to_sketch(input_rgb, netG_A, device, mode=args.mode,
                                      clahe_clip_limit=args.clahe_clip_limit)

    cv2.imwrite(args.output, cv2.cvtColor(final, cv2.COLOR_RGB2BGR))
    print(f"Saved final output to {args.output}")

    if args.save_raw:
        cv2.imwrite(args.save_raw, cv2.cvtColor(raw, cv2.COLOR_RGB2BGR))
        print(f"Saved raw (pre-processing) output to {args.save_raw}")


if __name__ == "__main__":
    main()