import base64
import functools
import os
import threading
import uuid

import cv2
import numpy as np
from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, jsonify
)

import auth
import model_service as ms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "static", "outputs")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}
MAX_VIDEO_FRAMES = 150  # safety cap so a long upload can't hang the server

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-me")

auth.init_db()

# In-memory video job store: job_id -> dict(percent, done, error, result).
# Fine for a single-process dev server; not meant to survive a restart.
VIDEO_JOBS = {}
VIDEO_JOBS_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------

def login_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("username"):
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        ok, message = auth.create_user(username, password)
        if ok:
            flash("Account created. Please log in.", "success")
            return redirect(url_for("login"))
        flash(message, "error")
    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if auth.verify_user(username, password):
            session["username"] = username
            return redirect(request.args.get("next") or url_for("home"))
        flash("Invalid username or password.", "error")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------
# Home
# ---------------------------------------------------------------------------

@app.route("/")
@login_required
def home():
    return render_template("home.html")


# ---------------------------------------------------------------------------
# Photo mode (synchronous - a single image is fast enough for a normal
# request/response cycle, so no job/progress machinery needed here).
# ---------------------------------------------------------------------------

@app.route("/photo", methods=["GET", "POST"])
@login_required
def photo():
    result = None
    metrics_sketch = None
    metrics_regen = None

    if request.method == "POST":
        file = request.files.get("photo")
        if not file or file.filename == "":
            flash("Please choose an image file.", "error")
            return render_template("photo.html", result=None, metrics_sketch=None, metrics_regen=None)

        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in ALLOWED_IMAGE_EXT:
            flash("Unsupported image type.", "error")
            return render_template("photo.html", result=None, metrics_sketch=None, metrics_regen=None)

        uid = uuid.uuid4().hex
        in_path = os.path.join(UPLOAD_DIR, f"{uid}{ext}")
        file.save(in_path)

        frame_bgr = cv2.imread(in_path)
        if frame_bgr is None:
            flash("Could not read that image file.", "error")
            return render_template("photo.html", result=None, metrics_sketch=None, metrics_regen=None)

        outputs = ms.process_photo_bgr(frame_bgr, mode="static")

        names = {}
        for key in ("original", "sketch", "regen"):
            fname = f"{uid}_{key}.png"
            fpath = os.path.join(OUTPUT_DIR, fname)
            cv2.imwrite(fpath, cv2.cvtColor(outputs[key], cv2.COLOR_RGB2BGR))
            names[key] = fname

        result = names
        metrics_sketch = outputs["metrics_sketch"]
        metrics_regen = outputs["metrics_regen"]

    return render_template(
        "photo.html", result=result, metrics_sketch=metrics_sketch, metrics_regen=metrics_regen
    )


# ---------------------------------------------------------------------------
# Video mode - runs as a background job so the page can show a real progress
# bar instead of a blank, frozen tab while frames are processed.
# ---------------------------------------------------------------------------

def _process_video_job(job_id, in_path, uid):
    def set_state(**kwargs):
        with VIDEO_JOBS_LOCK:
            VIDEO_JOBS[job_id].update(kwargs)

    try:
        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            set_state(done=True, error="Could not read that video file.")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        target_frames = min(total_frames, MAX_VIDEO_FRAMES) if total_frames else MAX_VIDEO_FRAMES
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        size = (ms.IMG_SIZE, ms.IMG_SIZE)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        names = {
            "original": f"{uid}_original.mp4",
            "sketch": f"{uid}_sketch.mp4",
            "regen": f"{uid}_regen.mp4",
        }
        writers = {
            key: cv2.VideoWriter(os.path.join(OUTPUT_DIR, fname), fourcc, fps, size)
            for key, fname in names.items()
        }

        frame_count = 0
        sketch_sums = {"EdgeSSIM": 0.0, "PSNR": 0.0, "MAE": 0.0}
        regen_sums = {"PSNR": 0.0, "SSIM": 0.0, "MAE": 0.0, "MSE": 0.0}

        while frame_count < MAX_VIDEO_FRAMES:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            outputs = ms.process_photo_bgr(frame_bgr, mode="video")
            for key in ("original", "sketch", "regen"):
                writers[key].write(cv2.cvtColor(outputs[key], cv2.COLOR_RGB2BGR))
            for k, v in outputs["metrics_sketch"].items():
                if v != float("inf"):
                    sketch_sums[k] += v
            for k, v in outputs["metrics_regen"].items():
                if v != float("inf"):
                    regen_sums[k] += v
            frame_count += 1

            percent = int(min(99, (frame_count / target_frames) * 100)) if target_frames else 50
            set_state(percent=percent)

        cap.release()
        for w in writers.values():
            w.release()

        if frame_count == 0:
            set_state(done=True, error="No frames could be read from that video.")
            return

        result = {
            "names": names,
            "metrics_sketch": {k: round(v / frame_count, 4) for k, v in sketch_sums.items()},
            "metrics_regen": {k: round(v / frame_count, 4) for k, v in regen_sums.items()},
            "capped": total_frames > MAX_VIDEO_FRAMES,
        }
        set_state(percent=100, done=True, error=None, result=result)

    except Exception as exc:  # keep the job endpoint informative instead of hanging forever
        set_state(done=True, error=f"Processing failed: {exc}")


@app.route("/video")
@login_required
def video():
    return render_template("video.html")


@app.route("/video/start", methods=["POST"])
@login_required
def video_start():
    file = request.files.get("video")
    if not file or file.filename == "":
        return jsonify({"error": "Please choose a video file."}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_VIDEO_EXT:
        return jsonify({"error": "Unsupported video type."}), 400

    uid = uuid.uuid4().hex
    in_path = os.path.join(UPLOAD_DIR, f"{uid}{ext}")
    file.save(in_path)

    job_id = uid
    with VIDEO_JOBS_LOCK:
        VIDEO_JOBS[job_id] = {"percent": 0, "done": False, "error": None, "result": None}

    thread = threading.Thread(target=_process_video_job, args=(job_id, in_path, uid), daemon=True)
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/video/progress/<job_id>")
@login_required
def video_progress(job_id):
    with VIDEO_JOBS_LOCK:
        job = VIDEO_JOBS.get(job_id)
    if job is None:
        return jsonify({"error": "Unknown job id."}), 404
    return jsonify(job)


# ---------------------------------------------------------------------------
# Live mode - browser sends one webcam frame at a time, server returns 3
# images plus both metrics dicts for that frame.
# ---------------------------------------------------------------------------

@app.route("/live")
@login_required
def live():
    return render_template("live.html")


@app.route("/live/frame", methods=["POST"])
@login_required
def live_frame():
    payload = request.get_json(silent=True) or {}
    data_url = payload.get("image", "")
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    if not data_url:
        return jsonify({"error": "No image received"}), 400

    try:
        img_bytes = base64.b64decode(data_url)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise ValueError("Could not decode image")
    except Exception as exc:
        return jsonify({"error": f"Bad image data: {exc}"}), 400

    outputs = ms.process_photo_bgr(frame_bgr, mode="live")

    response = {}
    for key in ("original", "sketch", "regen"):
        png_bytes = ms.rgb_to_png_bytes(outputs[key])
        response[key] = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    response["metrics_sketch"] = outputs["metrics_sketch"]
    response["metrics_regen"] = outputs["metrics_regen"]

    return jsonify(response)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
