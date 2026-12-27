"""Image preprocessing for Muse Glimmer 1.5 vision (--mmproj)."""

import base64
from io import BytesIO
import math
from pathlib import Path
import urllib.request

from PIL import Image

PATCH_SIZE = 14
MERGE_SIZE = 2
FACTOR = PATCH_SIZE * MERGE_SIZE  # 28 px per merged visual token edge
DEFAULT_MAX_TOKENS = 1024  # 896x896 = 32x32 merged tokens (matches clip.vision.image_size=896)

IMAGE_START_TOKEN = 200080  # <|image_start|>
IMAGE_END_TOKEN = 200081    # <|image_end|>
IMAGE_PATCH_TOKEN = 200092  # <|patch|>


def _load_pil(url: str) -> Image.Image:
    if not isinstance(url, str) or not url:
        raise ValueError("image_url must be a nonempty string")
    if url.startswith("data:"):
        head, sep, data = url.partition(",")
        if not sep or ";base64" not in head:
            raise ValueError("data: image_url must be base64-encoded")
        raw = base64.b64decode(data)
        return Image.open(BytesIO(raw)).convert("RGB")
    if url.startswith(("http://", "https://")):
        req = urllib.request.Request(url, headers={"User-Agent": "brrred/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read(32 << 20)
        return Image.open(BytesIO(raw)).convert("RGB")
    path = Path(url.removeprefix("file://"))
    if not path.is_file():
        raise ValueError(f"image file not found: {url}")
    return Image.open(path).convert("RGB")


def preprocess_image(url: str, *, max_tokens: int = DEFAULT_MAX_TOKENS) -> tuple[int, int, bytes]:
    """Decode and resize an image to (H_p, W_p, rgb_bytes) with H_p, W_p even and (H_p/2)*(W_p/2) <= max_tokens."""
    img = _load_pil(url)
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError("invalid image dimensions")
    # Preserve aspect ratio while fitting within max_tokens merged 28x28 blocks (at least 1x1 block).
    max_pixels = max_tokens * FACTOR * FACTOR
    scale = min(1.0, math.sqrt(max_pixels / float(w * h)))
    tw = max(FACTOR, int(round((w * scale) / FACTOR)) * FACTOR)
    th = max(FACTOR, int(round((h * scale) / FACTOR)) * FACTOR)
    while (tw // FACTOR) * (th // FACTOR) > max_tokens:
        if tw >= th and tw > FACTOR:
            tw -= FACTOR
        elif th > FACTOR:
            th -= FACTOR
        else:
            break
    if (tw, th) != (w, h):
        img = img.resize((tw, th), Image.Resampling.BILINEAR)
    h_p = th // PATCH_SIZE
    w_p = tw // PATCH_SIZE
    return h_p, w_p, img.tobytes()
