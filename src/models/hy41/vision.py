"""Image preprocessing and token expansion for HY4.1 Flash vision."""

from __future__ import annotations

import math

from PIL import Image

from src.models.glimmer.vision import _load_pil

PATCH_SIZE = 16
MERGE_SIZE = 2
FACTOR = PATCH_SIZE * MERGE_SIZE  # 32 px per merged visual token edge
MIN_PIXELS = 4096
MAX_PIXELS = 4194304  # 2048x2048 (matches processor_config.json)

IMAGE_START_TOKEN = 120118
IMAGE_END_TOKEN = 120119
IMAGE_TOKEN = 120120


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """Match HYV4VLImageProcessor smart_resize (factor=32, 4096..4194304 px)."""
    if min(height, width, factor, min_pixels) <= 0 or max_pixels < min_pixels:
        raise ValueError("image dimensions and pixel limits must be positive")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("image aspect ratio must not exceed 200")
    h = round(height / factor) * factor
    w = round(width / factor) * factor
    if h * w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / scale / factor) * factor)
        w = max(factor, math.floor(width / scale / factor) * factor)
    elif h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * scale / factor) * factor
        w = math.ceil(width * scale / factor) * factor
    h, w = max(h, factor), max(w, factor)
    while h * w > max_pixels:
        if h >= w and h > factor:
            h -= factor
        elif w > factor:
            w -= factor
        else:
            break
    if h * w > max_pixels:
        raise ValueError("resized image exceeds max_pixels")
    return h, w


def preprocess_image(url: str, *, max_pixels: int = MAX_PIXELS) -> tuple[int, int, bytes]:
    """Decode and smart-resize an image to (gh, gw, rgb_bytes) with gh, gw even."""
    img = _load_pil(url)
    w, h = img.size
    th, tw = smart_resize(h, w, max_pixels=max_pixels)
    if (tw, th) != (w, h):
        img = img.resize((tw, th), Image.Resampling.LANCZOS)
    return th // PATCH_SIZE, tw // PATCH_SIZE, img.tobytes()


def extract_hy41_images(messages: list[dict]) -> tuple[list[dict], list[tuple[int, int, bytes]]]:
    """Validate messages and extract/preprocess any OpenAI image_url parts for HY4.1."""
    out_msgs: list[dict] = []
    raw_images: list[tuple[int, int, bytes]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("expected a chat message")
        role = msg.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError("unsupported message role")
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("expected content part object")
                ptype = part.get("type")
                if ptype == "text":
                    parts.append({"type": "text", "text": str(part.get("text", ""))})
                elif ptype in ("image_url", "image") or "image_url" in part or "image" in part:
                    if role in ("system", "developer"):
                        raise ValueError("system message cannot contain images")
                    img_field = part.get("image_url", part.get("image"))
                    url = img_field.get("url") if isinstance(img_field, dict) else img_field
                    raw_images.append(preprocess_image(url))
                    parts.append({"type": "image"})
                else:
                    raise ValueError(f"unsupported content part type: {ptype}")
            item = dict(msg)
            item["content"] = parts
            out_msgs.append(item)
        else:
            item = dict(msg)
            item["content"] = "" if content is None else str(content)
            out_msgs.append(item)
    return out_msgs, raw_images


def expand_vision_ids(
    ids: list[int], raw_images: list[tuple[int, int, bytes]]
) -> tuple[list[int], tuple[tuple[int, int, int, bytes], ...]]:
    """Expand each HY4.1 IMAGE_TOKEN (120120) into (gh/2)*(gw/2 + 1) tokens and record spans."""
    if not raw_images:
        return ids, ()
    out: list[int] = []
    spans: list[tuple[int, int, int, bytes]] = []
    img_idx = 0
    for tok in ids:
        if tok == IMAGE_TOKEN:
            if img_idx >= len(raw_images):
                raise ValueError("unexpected image placeholder in HY4.1 prompt")
            gh, gw, rgb = raw_images[img_idx]
            img_idx += 1
            n_vis = (gh // 2) * (gw // 2 + 1)
            offset = len(out)
            out.extend([IMAGE_TOKEN] * n_vis)
            spans.append((offset, gh, gw, rgb))
        else:
            out.append(tok)
    if img_idx != len(raw_images):
        raise ValueError("HY4.1 image placeholder count mismatch")
    return out, tuple(spans)
