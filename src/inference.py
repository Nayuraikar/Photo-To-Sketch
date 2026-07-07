"""
Full inference pipeline, CLI usage:

  python inference.py --input photo.jpg --output sketch.png --mode static
  python inference.py --input sketch.png --output photo.png --mode static --reverse
  python inference.py --input photo.jpg --output sketch.png --mode static --clahe-clip-limit 2.5

Requires a checkpoint file (the one you downloaded from Kaggle) at
../checkpoints/best_model.pt by default — override with --checkpoint.

NOTE: photo_to_sketch() still uses pep_pipeline.apply_pep() (the forward-tuned
7-stage PEP). sketch_to_photo() now uses reconstruction_post.py's dedicated,
independently-designed post-process instead — it no longer shares PEP's
MODE_PRESETS. See reconstruction_post.py's module docstring for why: PEP's
color-reference stages get the sketch itself as "reference," which carries
almost no real color info, so they couldn't correct netG_B's color output
regardless of tuning. Reconstruction now gets its own minimal, non-shared
pipeline (mild denoise + self-referential block-wise color-blotch correction).
"""
import argparse
import os
import cv2
import numpy as np
import torch
from torchvision import transforms

from models import load_generators
from edge_priors import compute_edge_priors
from pep_pipeline import apply_pep
from reconstruction_post import apply_reconstruction_post

IMG_SIZE = 256
NORMALIZE = transforms.Normalize([0.5] * 3, [0.5] * 3)


def load_rgb(path, size=IMG_SIZE):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
    return img


def to_tensor(img_rgb_uint8, device):
    t = torch.from_numpy(img_rgb_uint8).permute(2, 0, 1).float() / 255.0
    t = NORMALIZE(t)
    return t.unsqueeze(0).to(device)


def tensor_to_rgb(t):
    arr = ((t.squeeze(0).cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    return arr.transpose(1, 2, 0)


def photo_to_sketch(photo_rgb, netG_A, device, mode="static", skip_stages=None, clahe_clip_limit=None):
    """
    Convert photo to sketch using CycleGAN + PEP pipeline.
    Returns (raw_sketch_rgb, final_sketch_rgb): pre-PEP and post-PEP sketches
    """
    edges = compute_edge_priors(photo_rgb).unsqueeze(0).to(device)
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
                     correct_blotches=True, denoise_h=10, denoise_hcolor=10, skip_denoise=False):
    """
    Convert sketch to photo using CycleGAN + a dedicated reconstruction post-process
    (reconstruction_post.py) — NOT the forward-direction PEP preset.

    Args:
        sketch_rgb: RGB sketch as numpy array (H, W, 3)
        netG_B: Generator network (sketch -> photo)
        device: torch device
        mode: kept for API compatibility; reconstruction post-process is not mode-dependent
        darken_factor: pre-processing darkening (default 0.7). DIAGNOSTIC: set to 1.0
            to disable darkening entirely. If your sketch has a true-white paper
            background, darkening turns it into a flat mid-gray the generator may
            never have seen during training — a large out-of-distribution flat
            region is a classic trigger for hallucinated color blobs in GANs.
        correct_blotches: whether to run block-wise color-blotch correction. Default True.
        denoise_h / denoise_hcolor: strength params for fastNlMeansDenoisingColored.
            DIAGNOSTIC: lower these (e.g. 3, 3) or use skip_denoise=True to see if
            heavy denoising is flattening structure the generator relies on.
        skip_denoise: if True, skip the NLM denoise step entirely (diagnostic).

    Returns:
        (raw_photo_rgb, final_photo_rgb)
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
    final_photo = apply_reconstruction_post(raw_photo_rgb, correct_blotches=correct_blotches)
    return raw_photo_rgb, final_photo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    parser.add_argument("--mode", default="static", choices=["static", "video", "live"])
    parser.add_argument("--reverse", action="store_true", help="Sketch -> Photo instead of Photo -> Sketch")
    parser.add_argument("--save-raw", default=None, help="Optional path to also save the pre-processing raw output")
    parser.add_argument("--clahe-clip-limit", type=float, default=None,
                        help="Optional override for CLAHE clip limit, forward direction only.")
    parser.add_argument("--no-blotch-correct", action="store_true",
                        help="Reverse direction only: disable block-wise color-blotch correction.")
    parser.add_argument("--darken-factor", type=float, default=0.7,
                        help="Reverse direction only, DIAGNOSTIC: pre-generator darkening "
                             "multiplier. Try 1.0 to disable darkening and check if that "
                             "removes the large color-wash/blue-cast artifact.")
    parser.add_argument("--denoise-h", type=float, default=10,
                        help="Reverse direction only, DIAGNOSTIC: luminance denoise strength "
                             "(fastNlMeansDenoisingColored 'h' param). Try 3 for much weaker denoise.")
    parser.add_argument("--denoise-hcolor", type=float, default=10,
                        help="Reverse direction only, DIAGNOSTIC: color denoise strength "
                             "(fastNlMeansDenoisingColored 'hColor' param). Try 3 for much weaker denoise.")
    parser.add_argument("--skip-denoise", action="store_true",
                        help="Reverse direction only, DIAGNOSTIC: skip NLM denoise entirely.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    netG_A, netG_B = load_generators(args.checkpoint, device=device)

    input_rgb = load_rgb(args.input)

    if args.reverse:
        raw, final = sketch_to_photo(input_rgb, netG_B, device, mode=args.mode,
                                      correct_blotches=not args.no_blotch_correct,
                                      darken_factor=args.darken_factor,
                                      denoise_h=args.denoise_h,
                                      denoise_hcolor=args.denoise_hcolor,
                                      skip_denoise=args.skip_denoise)
    else:
        raw, final = photo_to_sketch(input_rgb, netG_A, device, mode=args.mode,
                                      clahe_clip_limit=args.clahe_clip_limit)

    cv2.imwrite(args.output, cv2.cvtColor(final, cv2.COLOR_RGB2BGR))
    print(f"Saved final output to {args.output}")

    if args.save_raw:
        cv2.imwrite(args.save_raw, cv2.cvtColor(raw, cv2.COLOR_RGB2BGR))
        print(f"Saved raw (pre-processing) output to {args.save_raw}")


if __name__ == "__main__":
    main()