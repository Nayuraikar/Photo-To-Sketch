# Web App — Photo to Sketch

A self-contained Flask web application that wraps the `src/` inference pipeline with a clean browser UI. Supports photo uploads, video processing, and real-time webcam sketching.

---

## Structure

```
webapp/
├── app.py                ← Flask routes (photo, video, live, auth)
├── auth.py               ← Login / signup / session helpers
├── model_service.py      ← Lazy model loader; calls src/inference.py
├── users.db              ← SQLite auth database (auto-created on first run)
├── templates/
│   ├── base.html         ← Shared layout: navbar, flash messages
│   ├── home.html         ← Mode picker (Photo / Video / Live)
│   ├── login.html        ← Login page
│   ├── signup.html       ← Signup page
│   ├── photo.html        ← Photo upload + results + metrics
│   ├── video.html        ← Video upload + progress bar + results
│   └── live.html         ← Webcam live feed + real-time results
└── static/
    ├── style.css         ← Inter font, blue-accented dashboard UI
    ├── uploads/          ← Temporary input files (auto-created)
    └── outputs/          ← Output images and videos (auto-created)
```

The webapp sits **next to** `src/` and `checkpoints/` — `model_service.py` resolves all paths relative to the project root automatically.

---

## Prerequisites

Make sure both checkpoints are present:

```
checkpoints/
  best_modelA.pt    ← G_A: photo → sketch
  best_modelB.pt    ← G_B: sketch → photo (used for regeneration)
```

---

## Installation

Activate the project's existing virtual environment and install Flask:

```bash
source venv/bin/activate
pip install flask
```

All other dependencies (`torch`, `torchvision`, `opencv-contrib-python`, `scikit-image`) are already required by `src/` and should already be installed.

> **OpenCV conflict?**
> ```bash
> pip uninstall opencv-python opencv-python-headless -y
> pip install opencv-contrib-python
> ```

---

## Running

```bash
source venv/bin/activate
python webapp/app.py
```

Open `http://localhost:5000` in your browser. On the first run, `users.db` is created automatically — create an account via Sign Up, then log in.

---

## Modes

All three modes run the same underlying pipeline:

1. **Original** — the uploaded image/frame, resized to 256×256.
2. **Final sketch (after PEP)** — output of `G_A` + 7-stage PEP post-processing.
3. **Regeneration** — the **raw G_A output** (pre-PEP) fed through `G_B`, reconstructing the photo. This matches the evaluation methodology in `src/visual_identity_check.py`.

### Photo Mode
Upload a single image (drag-and-drop or click to browse). The three outputs and two metrics panels are returned in one request.

### Video Mode
Upload an MP4, MOV, AVI, or MKV file. Processing runs as a background job with a live progress bar. Frames are capped at `MAX_VIDEO_FRAMES` (default: 150, configurable in `app.py`). Metrics shown are per-frame averages.

### Live Mode
Uses the browser webcam API. A frame is captured and sent to `/live/frame` approximately twice per second. Results and metrics update in real-time. Nothing is saved to disk.

---

## Metrics

Two panels are shown for every mode:

| Panel | Metrics | Notes |
|---|---|---|
| **Sketch vs. Photo** | EdgeSSIM, PSNR, MAE | EdgeSSIM (SSIM of Canny edge maps) is the primary structural signal. PSNR/MAE are photo-referenced diagnostics only. |
| **Regeneration vs. Photo** | PSNR, SSIM, MAE, MSE | Standard pixel metrics — meaningful here since both images are photos. |

---

## Configuration

| Setting | Location | Default | Notes |
|---|---|---|---|
| `MAX_VIDEO_FRAMES` | `app.py` | `150` | Caps video length to prevent long server hangs |
| `SECRET_KEY` | `app.py` / env var | hardcoded dev key | Set `SECRET_KEY` env var for any non-local deployment |
| Live capture interval | `templates/live.html` (`INTERVAL_MS`) | `500ms` | Increase to reduce server load on slow machines |

---

## Notes

- All inference runs on **CPU** — no GPU required.
- Auth is intentionally minimal: hashed passwords via `werkzeug.security`, no email verification or password reset.
- The `uploads/` and `outputs/` directories are managed automatically and are gitignored.
