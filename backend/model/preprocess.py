import io
import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)


def load_image(source) -> Image.Image:
    """Accepts a filepath, raw bytes, or an already-open PIL Image."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(source)).convert("RGB")
    return Image.open(source).convert("RGB")


def preprocess_image(source) -> np.ndarray:
    """
    Returns a (1, 224, 224, 3) float32 array ready for model.predict().
    """
    img = load_image(source)
    img = img.resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr
