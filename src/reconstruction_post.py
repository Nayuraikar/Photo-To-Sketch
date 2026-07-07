"""
Reconstruction (Sketch -> Photo) post-processing — v3.

v1 (block-wise, whole-image) FAILED: splitting the entire image into a grid and
pulling "outlier" blocks toward the image's global median color conflated two
different things that look identical to a pure block-deviation metric:
  - "this region is a different color because it's hair/background/clothing"
    (completely normal, present in every real photo)
  - "this region is a hallucinated color artifact"
Diagnostic data confirmed this: real, unmodified photos already show block
deviations of 15-57 units just from normal content, so a global threshold either
does nothing or over-corrects legitimate variation everywhere.

v2 scoped correction to ONLY the face-skin region (via face_landmarker.task),
blending outlier pixels toward that face's OWN median skin tone. This fixed
"blotches" that were confined to the face, but left a different artifact
completely untouched: color bleeding across structural edges (hair -> face,
face -> background, etc). By design v2 never looks outside the face mask, so
bleed into/out of hair, the hair-clip, or the background survives unchanged.
That's the "too much color bleeding" artifact reported against v2 output.

v3 adds a stage BEFORE the face-scoped correction to address that specific
failure mode: STAGE_CHROMA_GUIDED_FILTER. Color bleeding is, structurally,
"chroma (LAB a/b) that has smeared across a boundary the luminance (L) channel
still resolves sharply." Standard fix: an edge-aware guided filter applied only
to a/b, using L as the guide. Wherever a real structural edge exists in L, the
guided filter pulls a/b back to align with it; wherever there's no edge (a
genuinely smooth, uniform-color area), nothing happens. This is NOT the v1
mistake: v1 flagged "outlier" blocks purely by deviation-from-global-median with
no reference to structure at all, which is exactly why it couldn't tell hair
from an artifact. This stage never compares to a global median; it only
re-aligns chroma to edges that are already there in the image, image-wide, so
it also fixes bleed in hair/background that v2's face-only mask structurally
could not reach.

Order in v3: mild bilateral denoise -> chroma-edge alignment (whole image) ->
face-scoped skin-tone outlier correction (unchanged from v2, still useful for
blotches confined to skin that aren't a boundary-bleed issue).

CAVEAT (real, not fully solved): the guided filter is a soft edge-aware
smoothing operation, not a deconvolution — it reduces bleed extent and pulls
values back toward the correct side of an edge, it does not perfectly invert a
blur. Pixels immediately adjacent to an edge (within ~1 filter radius) will
still show partial residual bleed. Increasing `chroma_radius` trades more
correction for a higher chance of oversmoothing genuinely soft color
transitions (e.g. blush gradients, soft lighting falloff). Tune per dataset.

Also unchanged from v2: the face landmarker detects facial geometry, not
literal pixel occlusion — if hair physically crosses the face region, those
hair-colored pixels are still "inside" the convex hull for the second stage.
This is still a heuristic post-hoc patch, not a substitute for retraining
netG_B on more diverse lighting/background data — see reconstruction
limitations note in the disclosure.
"""
import os
import cv2
import numpy as np

FACE_LANDMARKER_MODEL_PATH = "face_landmarker.task"

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

# Requires opencv-contrib-python for ximgproc (guided filter) — same dependency
# pep_pipeline.py already requires, so no new install if that's working.
try:
    from cv2.ximgproc import guidedFilter
except ImportError as e:
    raise ImportError(
        "cv2.ximgproc not found. Install with: pip install opencv-contrib-python "
        "(uninstall plain opencv-python first if present, they conflict)."
    ) from e

_LANDMARKER = None
_LANDMARKER_CHECKED = False


def _get_landmarker():
    """Lazily creates and caches a single FaceLandmarker instance. Returns None
    if mediapipe isn't installed or the model file isn't found — callers should
    treat that as 'skip correction, return image unchanged' rather than error."""
    global _LANDMARKER, _LANDMARKER_CHECKED
    if _LANDMARKER_CHECKED:
        return _LANDMARKER
    _LANDMARKER_CHECKED = True
    if not MEDIAPIPE_AVAILABLE or not os.path.exists(FACE_LANDMARKER_MODEL_PATH):
        _LANDMARKER = None
        return None
    base_options = mp_python.BaseOptions(model_asset_path=FACE_LANDMARKER_MODEL_PATH)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options, running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1, min_face_detection_confidence=0.3, min_face_presence_confidence=0.3,
    )
    _LANDMARKER = mp_vision.FaceLandmarker.create_from_options(options)
    return _LANDMARKER


def stage_mild_bilateral(img_rgb):
    """Conservative denoise for reconstruction — deliberately NOT using the
    forward-direction tuned bilateral params."""
    return cv2.bilateralFilter(img_rgb, d=7, sigmaColor=50, sigmaSpace=50)


def stage_chroma_guided_filter(img_rgb, radius=20, eps=60):
    """NEW in v3 — fixes color bleeding across structural edges, image-wide.

    Converts to LAB, then guided-filters the a/b (chroma) channels using L
    (luminance) as the guide. Wherever the luminance channel still resolves a
    real edge (hair/skin boundary, skin/background boundary, etc.) the chroma
    on either side gets pulled back toward consistency with that edge instead
    of smearing across it. Areas with no real luminance edge are left alone.

    radius: how far a bleeding pixel can be "reached back" toward the correct
        side of an edge. Larger = corrects wider bleed halos, but risks
        flattening genuinely soft color transitions (e.g. cheek blush).
    eps: guided filter's edge-sensitivity term (in LAB units^2). Smaller = only
        very sharp luminance edges are respected; larger = softer luminance
        transitions also count as edges worth aligning chroma to.

    This is NOT a global-median outlier correction (that was v1's mistake) —
    it never compares a pixel to any whole-image or whole-face statistic. It
    only asks "does the luminance channel have structure here that the chroma
    channel should be following," which is a property of every real photo,
    not something specific to artifacts.
    """
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]
    a_aligned = guidedFilter(L, a, radius, eps)
    b_aligned = guidedFilter(L, b, radius, eps)
    lab[:, :, 1] = a_aligned
    lab[:, :, 2] = b_aligned
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _face_mask(img_rgb, feather=15):
    """Returns a feathered (0.0-1.0) alpha mask of the detected face region, or
    None if no face was detected / landmarker unavailable."""
    landmarker = _get_landmarker()
    if landmarker is None:
        return None
    h, w = img_rgb.shape[:2]
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        return None
    pts = np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]], dtype=np.float32)
    hull = cv2.convexHull(pts.astype(np.int32))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=feather)
    return mask.astype(np.float32) / 255.0


def correct_skin_tone(img_rgb, distance_threshold=18.0, max_blend=0.9):
    """Corrects color-artifact pixels WITHIN the detected face region only,
    referenced against that same face's own median skin tone (LAB a/b) — not
    the whole image's median. Returns (corrected_img, n_pixels_corrected).
    If no face is detected, returns the image unchanged (n=0) rather than
    falling back to any whole-image correction.

    Unchanged from v2 — this stage still only helps with in-face blotches. The
    new stage_chroma_guided_filter (run before this) is what handles bleeding
    across boundaries and outside the face."""
    mask = _face_mask(img_rgb)
    if mask is None:
        return img_rgb, 0

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a, b = lab[:, :, 1], lab[:, :, 2]

    face_px = mask > 0.5
    if face_px.sum() < 100:
        return img_rgb, 0

    med_a = float(np.median(a[face_px]))
    med_b = float(np.median(b[face_px]))
    dist = np.sqrt((a - med_a) ** 2 + (b - med_b) ** 2)

    excess = np.clip((dist - distance_threshold) / distance_threshold, 0, 1)
    blend_w = excess * mask * max_blend

    new_a = a * (1 - blend_w) + med_a * blend_w
    new_b = b * (1 - blend_w) + med_b * blend_w
    lab[:, :, 1] = np.clip(new_a, 0, 255)
    lab[:, :, 2] = np.clip(new_b, 0, 255)

    corrected = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    n_corrected = int((blend_w > 0.05).sum())
    return corrected, n_corrected


def apply_reconstruction_post(raw_photo_rgb, correct_blotches=True, correct_chroma_bleed=True,
                               chroma_radius=20, chroma_eps=60, verbose=False):
    """Full reconstruction-direction post-process. Call this instead of
    pep_pipeline.apply_pep() for the Sketch->Photo direction.

    New args (v3):
        correct_chroma_bleed: run the whole-image edge-aware chroma alignment
            stage. This is the fix for hair/face/background color bleeding.
            Default True.
        chroma_radius / chroma_eps: tuning knobs for that stage, see
            stage_chroma_guided_filter's docstring. Increase chroma_radius if
            bleeding is still visible; decrease it if soft transitions
            (blush, lighting falloff) start looking flattened/blocky.
    """
    img = stage_mild_bilateral(raw_photo_rgb.copy())
    if correct_chroma_bleed:
        img = stage_chroma_guided_filter(img, radius=chroma_radius, eps=chroma_eps)
    n_corrected = 0
    if correct_blotches:
        img, n_corrected = correct_skin_tone(img)
    if verbose:
        bleed_note = "chroma-bleed fix applied" if correct_chroma_bleed else "chroma-bleed fix SKIPPED"
        if n_corrected == 0:
            print(f"  [reconstruction_post] {bleed_note}; no face detected or no blotch correction needed")
        else:
            print(f"  [reconstruction_post] {bleed_note}; corrected {n_corrected} face-region pixels")
    return img