import base64
from io import BytesIO
import unittest

from PIL import Image

from src.chat_model import _expand_vision_ids
from src.models.glimmer.functions import normalize_content
from src.models.glimmer.vision import (
    IMAGE_END_TOKEN,
    IMAGE_PATCH_TOKEN,
    IMAGE_START_TOKEN,
    preprocess_image,
)


def _png_data_url(width, height, color=(200, 40, 20)):
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class GlimmerVisionTest(unittest.TestCase):
    def test_preprocess_sizes(self):
        # 56x28 -> 4x2 patches (2x1 merged visual tokens)
        h_p, w_p, rgb = preprocess_image(_png_data_url(56, 28))
        self.assertEqual((h_p, w_p), (2, 4))
        self.assertEqual(len(rgb), h_p * w_p * 14 * 14 * 3)

        # Oversize image clamps to max_tokens merged blocks
        h_p, w_p, rgb = preprocess_image(_png_data_url(2000, 1000), max_tokens=64)
        self.assertEqual(h_p % 2, 0)
        self.assertEqual(w_p % 2, 0)
        self.assertLessEqual((h_p // 2) * (w_p // 2), 64)
        self.assertEqual(len(rgb), h_p * w_p * 14 * 14 * 3)

    def test_normalize_content_vision(self):
        url = _png_data_url(28, 28)
        parts = [
            {"type": "text", "text": "Describe: "},
            {"type": "image_url", "image_url": {"url": url, "detail": "auto"}},
        ]
        # Text-only mode rejects image_url
        with self.assertRaises(ValueError):
            normalize_content(parts)

        imgs = []
        norm = normalize_content(parts, images_out=imgs)
        self.assertEqual(norm, [{"type": "text", "text": "Describe: "}, {"type": "image"}])
        self.assertEqual(len(imgs), 1)
        self.assertEqual(imgs[0][:2], (2, 2))

    def test_expand_vision_ids(self):
        img1 = (4, 6, b"\x00" * (4 * 6 * 14 * 14 * 3))  # 2*3 = 6 visual tokens
        img2 = (2, 2, b"\x01" * (2 * 2 * 14 * 14 * 3))  # 1*1 = 1 visual token
        raw_ids = [200000, 10, IMAGE_PATCH_TOKEN, 20, IMAGE_PATCH_TOKEN, 30]
        ids, spans = _expand_vision_ids(raw_ids, [img1, img2])
        self.assertEqual(len(spans), 2)
        off1, h1, w1, _ = spans[0]
        off2, h2, w2, _ = spans[1]
        self.assertEqual((off1, h1, w1), (3, 4, 6))
        self.assertEqual(ids[off1 - 1], IMAGE_START_TOKEN)
        self.assertEqual(ids[off1:off1 + 6], [IMAGE_PATCH_TOKEN] * 6)
        self.assertEqual(ids[off1 + 6], IMAGE_END_TOKEN)
        self.assertEqual((off2, h2, w2), (12, 2, 2))
        self.assertEqual(ids[off2 - 1], IMAGE_START_TOKEN)
        self.assertEqual(ids[off2:off2 + 1], [IMAGE_PATCH_TOKEN])
        self.assertEqual(ids[off2 + 1], IMAGE_END_TOKEN)
        self.assertEqual(ids[-1], 30)


if __name__ == "__main__":
    unittest.main()
