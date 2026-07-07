# Photo-To-Sketch

A locally run pipeline for converting photos to sketches and vice versa using a trained GAN with Post-Enhancement Processing (PEP). This project supports static images, live capture, and video processing on a CPU.

## Features

- **Photo → Sketch (Forward):** Turn real-world photos into clean, detailed sketches.
- **Sketch → Photo (Reverse):** Attempt to reconstruct a photo from a sketch.
- **Post-Enhancement Processing (PEP):** Refines raw GAN output for cleaner tones, reduced noise, and crisper edges.
- **Multiple Modes:** Supports `static` (images), `live` (webcam), and `video` modes.

## Setup & Installation

### 1. Requirements

- Python 3.8+
- VSCode (recommended)

### 2. Set up the local environment

Clone the repository and set up a Python virtual environment:

```bash
git clone https://github.com/Nayuraikar/Photo-To-Sketch.git
cd Photo-To-Sketch
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** If you experience an `opencv-python` vs `opencv-contrib-python` conflict, run:
> ```bash
> pip uninstall opencv-python opencv-python-headless -y
> pip install opencv-contrib-python
> ```

### 3. Add Model Checkpoints

Ensure you have your trained checkpoint (`best_model.pt`) placed in the `checkpoints/` directory:

```text
Photo-To-Sketch/
  checkpoints/
    best_model.pt
```

## How to Run

### Test the Forward Pipeline (Photo → Sketch)

**Static Image:**
```bash
cd src
python inference.py --input /path/to/some_photo.jpg --output ../samples/output_sketch.png --mode static --save-raw ../samples/output_raw.png
```

**Live Webcam:**
```bash
cd src
python inference.py --input 0 --output ../samples/output_live.png --mode live
```

**Video:**
```bash
cd src
python inference.py --input /path/to/video.mp4 --output ../samples/output_video.mp4 --mode video
```

### Test the Reverse Pipeline (Sketch → Photo)

```bash
cd src
python inference.py --input ../samples/output_sketch.png --output ../samples/reconstructed_photo.png --mode static --reverse
```

## Evaluation & Tuning

To run quantitative evaluation (SSIM/PSNR/MAE) against ground truth images (assuming you have `testA` and `testB` pairs in `samples/`):

```bash
cd src
python evaluate.py --test-photos ../samples/testA --test-sketches ../samples/testB --checkpoint ../checkpoints/best_model.pt --mode static
```

Check the `diagnostics/` folder for a variety of scripts to diagnose, tune, and visualize different stages of the Post-Enhancement Processing (PEP) pipeline.
