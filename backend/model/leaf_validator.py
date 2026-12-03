import numpy as np

from model.preprocess import load_image

# Every frame is resized to this before any check runs, so the checks and
# thresholds below behave the same regardless of the source camera's
# resolution.
ANALYSIS_SIZE = (256, 256)

# --- Brightness: mean of the grayscale image, 0-255 scale ---
MIN_BRIGHTNESS = 35      # below this: rejected as "too dark"
MAX_BRIGHTNESS = 245     # above this: rejected as "too bright / overexposed"

# --- Sharpness: variance of a simple Laplacian edge filter ---
# Leaf veins, lesion edges, and torn/ragged margins give a real leaf photo
# plenty of high-frequency detail; an out-of-focus or motion-blurred frame
# is comparatively flat.
MIN_SHARPNESS = 25.0     # below this: rejected as "too blurry"

# --- Leaf-colored pixel ratio ---
# Uses the "Excess Green" vegetation index (ExG = 2G - R - B), a standard,
# well-established technique for separating foliage from background in
# photos -- much more reliable than a plain hue bucket, which can be
# fooled by skin tones (skin and pale wood can fall in the same hue range
# as a leaf). A second relational check (G-B bigger than R-G) catches
# yellowing/browning diseased leaves, which ExG alone under-detects, while
# still telling them apart from skin tones (skin has a bigger R-G gap than
# G-B; a yellowing leaf is the other way around).
EXG_THRESHOLD = 20                    # excess-green index threshold for "green enough"
YELLOW_BROWN_MARGIN = 15              # how much more (G-B) must exceed (R-G) to count as a
                                       # yellowing/browning leaf rather than wood/tan/skin
MEAN_VEG_THRESHOLD = 15               # whole-frame average vegetation score required (see below)
LEAF_MIN_SATURATION = 40              # excludes greys/whites/washed-out colors
LEAF_MIN_VALUE, LEAF_MAX_VALUE = 25, 250   # excludes near-black / blown-out pixels

NO_LEAF_RATIO = 0.10        # below this fraction of leaf-colored pixels: no leaf at all
UNCLEAR_LEAF_RATIO = 0.22   # below this (but above NO_LEAF_RATIO): leaf present but too small/unclear


def _grayscale(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def _laplacian_variance(gray: np.ndarray) -> float:
    """Cheap sharpness estimate using a 3x3 Laplacian kernel, applied via
    array shifts so no extra image-processing dependency (e.g. scipy/cv2)
    is required. Low variance == a flat, blurry image."""
    lap = (
        -4 * gray
        + np.roll(gray, 1, axis=0) + np.roll(gray, -1, axis=0)
        + np.roll(gray, 1, axis=1) + np.roll(gray, -1, axis=1)
    )
    lap = lap[1:-1, 1:-1]  # drop the wrapped-around border pixels
    return float(lap.var())


def analyze_frame(image_bytes: bytes) -> dict:
    """Returns the raw brightness / sharpness / leaf_ratio metrics for one
    frame. Exposed separately from validate_leaf_image() so callers (or
    tests) can inspect the numbers directly if needed."""
    img = load_image(image_bytes).resize(ANALYSIS_SIZE)
    rgb = np.asarray(img, dtype=np.float32)
    gray = _grayscale(rgb)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    exg = 2 * g - r - b                 # excess-green: positive for healthy foliage
    # Catches yellowing/browning leaves, which ExG alone under-detects,
    # while still excluding wood/tan/skin surfaces where (G-B) and (R-G)
    # are roughly balanced instead of (G-B) clearly winning.
    yb_score = (g - b) - (r - g)
    yellow_brown = (g > b) & (yb_score > YELLOW_BROWN_MARGIN)

    hsv = np.asarray(img.convert("HSV"), dtype=np.float32)
    sat, val = hsv[..., 1], hsv[..., 2]

    leaf_mask = (
        (exg > EXG_THRESHOLD) | yellow_brown
    ) & (sat >= LEAF_MIN_SATURATION) & (val >= LEAF_MIN_VALUE) & (val <= LEAF_MAX_VALUE)

    # A per-pixel threshold alone is fooled by ordinary photo noise/texture
    # on neutral surfaces (cardboard, flooring, wood grain): individually
    # borderline pixels randomly clear the threshold often enough to rack
    # up a deceptively high "leafy pixel" ratio even with no leaf in frame.
    # Averaging the raw vegetation scores over the WHOLE frame cancels out
    # that per-pixel noise (a real leaf's average is strongly positive; a
    # neutral surface's average sits near zero even if individual noisy
    # pixels spike above the per-pixel threshold here and there), so it's
    # used as a robust gate: only once the frame average clears this bar
    # do we trust the noisier per-pixel ratio to measure how much of the
    # frame the leaf actually covers (used for the "move closer" check).
    frame_veg_score = max(float(exg.mean()), float(yb_score.mean()))
    leaf_ratio = float(leaf_mask.mean()) if frame_veg_score >= MEAN_VEG_THRESHOLD else 0.0

    return {
        "brightness": float(gray.mean()),
        "sharpness": _laplacian_variance(gray),
        "leaf_ratio": leaf_ratio,
    }


def validate_leaf_image(image_bytes: bytes):
    """
    Checks one frame before it's allowed anywhere near the CNN.

    Returns (is_valid, message, metrics):
      - is_valid   -- True only if the frame is bright/sharp enough AND has
                       enough leaf-colored area to be worth classifying.
      - message    -- None when is_valid is True; otherwise a user-facing
                       explanation of why it was rejected (dark/blurry/no
                       leaf/leaf not clear), to show instead of a diagnosis.
      - metrics    -- the raw analyze_frame() numbers, for logging/debugging.
    """
    metrics = analyze_frame(image_bytes)

    if metrics["brightness"] < MIN_BRIGHTNESS:
        return False, (
            "Image is too dark to analyze. Move to better lighting and try again."
        ), metrics

    if metrics["brightness"] > MAX_BRIGHTNESS:
        return False, (
            "Image is too bright / overexposed. Reduce glare or direct light and try again."
        ), metrics

    if metrics["sharpness"] < MIN_SHARPNESS:
        return False, (
            "Image is too blurry to analyze. Hold the camera steady, "
            "focus on the leaf, and try again."
        ), metrics

    if metrics["leaf_ratio"] < NO_LEAF_RATIO:
        return False, (
            "No plant leaf detected. Please place a clear leaf in front of "
            "the camera and try again."
        ), metrics

    if metrics["leaf_ratio"] < UNCLEAR_LEAF_RATIO:
        return False, (
            "Leaf isn't clearly visible. Move closer so the leaf fills more "
            "of the frame, then try again."
        ), metrics

    return True, None, metrics
