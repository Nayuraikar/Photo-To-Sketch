# Photo-To-Sketch

A locally-run, GAN-powered pipeline that converts photos into pencil sketches (and back). Supports static images, video, and live webcam — all with a built-in Flask web app.

---

## How It Works

The pipeline has two models, each stored as a separate checkpoint:

| Model | File | Role |
|---|---|---|
| **G_A** (Photo → Sketch) | `checkpoints/best_modelA.pt` | CycleGAN generator that converts a photo into a raw sketch |
| **G_B** (Sketch → Photo) | `checkpoints/best_modelB.pt` | CycleGAN generator that reconstructs a photo from a sketch |

Both generators use the **EPI-ResNet** architecture, which accepts edge-prior maps (Sobel, Laplacian, Canny) alongside the image as an additional 3-channel input.

After `G_A` runs, the raw sketch goes through the **7-stage PEP pipeline** (`src/pep_pipeline.py`) that refines tone, sharpness, and noise.

The **regeneration** output is produced by passing the raw G_A sketch (pre-PEP) directly through `G_B` — matching the same forward pass used in evaluation scripts.

---

## Project Structure

```
photo-to-sketch/
├── checkpoints/
│   ├── best_modelA.pt        ← G_A: photo → sketch
│   └── best_modelB.pt        ← G_B: sketch → photo
├── src/
│   ├── inference.py          ← CLI entry point (photo_to_sketch, sketch_to_photo)
│   ├── models.py             ← EPIResnetGenerator architecture + load_generators()
│   ├── pep_pipeline.py       ← 7-stage post-enhancement pipeline
│   ├── edge_priors.py        ← Sobel / Laplacian / Canny edge extraction
│   ├── evaluation.py         ← Quantitative evaluation (SSIM, PSNR, MAE, identity)
│   ├── visual_identity_check.py  ← Visual grid: worst-identity-score rows
│   └── ablate_structural.py  ← PEP stage ablation + structural metric analysis
├── webapp/                   ← Flask web application (see webapp/README_WEBAPP.md)
├── diagnostics/              ← Diagnostic scripts for PEP tuning
├── eval_data/                ← Evaluation image sets
├── results/                  ← Evaluation outputs
├── samples/
│   ├── testA/                ← Sample photos
│   └── testB/                ← Sample sketches
├── requirements.txt
└── README.md
```

---

## Setup & Installation

### 1. Clone and create virtual environment

```bash
git clone https://github.com/Nayuraikar/Photo-To-Sketch.git
cd Photo-To-Sketch
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **OpenCV conflict?** If you hit an `opencv` import error, run:
> ```bash
> pip uninstall opencv-python opencv-python-headless -y
> pip install opencv-contrib-python
> ```

### 2. Add model checkpoints

Place both checkpoint files in the `checkpoints/` directory:

```
checkpoints/
  best_modelA.pt    ← G_A checkpoint
  best_modelB.pt    ← G_B checkpoint
```

---

## CLI Usage

### Photo → Sketch

```bash
cd src
python inference.py --input /path/to/photo.jpg --output ../samples/sketch.png --mode static
```

Save the raw pre-PEP sketch alongside the final output:

```bash
python inference.py --input /path/to/photo.jpg \
  --output ../samples/sketch_pep.png \
  --save-raw ../samples/sketch_raw.png \
  --mode static
```

### Sketch → Photo (Reconstruction)

```bash
cd src
python inference.py --input ../samples/sketch_raw.png \
  --output ../samples/reconstructed.png \
  --mode static --reverse
```

### Video

```bash
cd src
python inference.py --input /path/to/video.mp4 --output ../samples/sketch_video.mp4 --mode video
```

---

## Evaluation

Run quantitative evaluation against ground truth pairs:

```bash
cd src
python evaluation.py
```

Visualise the worst-scoring identity cases:

```bash
cd src
python visual_identity_check.py
```

Results and grid images are saved to `results/visual_identity_check/`.

---

## Web App

A full Flask web interface with Photo, Video, and Live (webcam) modes.

```bash
source venv/bin/activate
python webapp/app.py
```

Open `http://localhost:5000`, sign up, and log in.

See [`webapp/README_WEBAPP.md`](webapp/README_WEBAPP.md) for full details.

---

## Notes

- All processing runs on **CPU** — no GPU required.
- The `diagnostics/` folder contains standalone scripts for tuning individual PEP stages.
- `samples/testA` (photos) and `samples/testB` (sketches) are tracked; all other `samples/` content is gitignored.
