from hashlib import sha256
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tiny import pack
from src.core.gguf import GGUF, read_shards
from src.models.nemochonk import layout


class NemoChonkLayoutTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "model.gguf"

    def test_missing_or_incomplete(self):
        with self.assertRaises(FileNotFoundError):
            layout.target(self.path)
        partial = self.path.with_suffix(".gguf.part")
        partial.write_bytes(b"GGUF")
        with self.assertRaisesRegex(ValueError, "partial"):
            layout.target(partial)
        self.path.write_bytes(b"GGUF")
        with self.assertRaisesRegex(ValueError, "size"):
            layout.target(self.path)

    def test_pinned_directory_only(self):
        data = pack({"general.architecture": "nemochonk"},
                    {"expert": ((1, 2, 3, 32), 39, bytes(6*17))})
        header = data[:-6*17]
        self.path.write_bytes(data)
        with patch.multiple(layout, FILE_BYTES=len(data), HEADER_BYTES=len(header),
                            HEADER_SHA256=sha256(header).hexdigest()):
            tensors, meta = layout.target(self.path)
            self.assertEqual(meta["general.architecture"], "nemochonk")
            self.assertEqual(tensors["expert"].size, 6*17)
            with self.assertRaisesRegex(ValueError, "unsupported type 39"):
                GGUF(self.path)
            with self.assertRaisesRegex(ValueError, "unsupported type 39"):
                read_shards(self.path, headers_only=True)
            self.path.write_bytes(b"XXXX" + data[4:])
            with self.assertRaisesRegex(ValueError, "header"):
                layout.target(self.path)
            self.path.write_bytes(data[:-1])
            with self.assertRaisesRegex(ValueError, "size"):
                layout.target(self.path)

    @unittest.skipUnless(os.getenv("NEMOCHONK_TEST_MODEL") and os.getenv("NEMOCHONK_TEST_MTP"),
                         "requires pinned target and MTP headers")
    def test_mtp_pair(self):
        model, mtp = os.environ["NEMOCHONK_TEST_MODEL"], os.environ["NEMOCHONK_TEST_MTP"]
        with self.assertRaisesRegex(ValueError, "size"):
            layout.target(mtp)
        with self.assertRaisesRegex(ValueError, "size"):
            layout.draft(model)
        trunk, a = layout.target(model)
        head, b = layout.draft(mtp)
        self.assertEqual(b["nemochonk.nextn_predict_layers"], 1)
        self.assertEqual(b["nemochonk.block_count"], a["nemochonk.block_count"] + 1)
        self.assertEqual(head["blk.40.nextn.eh_proj.weight"].shape, (1, 1, 3072, 6144))
        for k in a.keys() | b.keys():
            if k.startswith("tokenizer."):
                self.assertEqual(a[k], b[k], k)
        for k in ("output.weight", "token_embd.weight"):
            self.assertEqual((trunk[k].kind, trunk[k].shape), (head[k].kind, head[k].shape))
