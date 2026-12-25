from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
from tiny import metadata, pack, tiny

from src.core.gguf import GGUF, MAX_BYTES, Reader, read_shards
from src.models.qwen4.layout import Layout


class FixtureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fixture.gguf"

    def test_header_only(self):
        # A sparse file larger than the fixture budget with one declared F32 tensor.
        size = MAX_BYTES + 4
        header = pack(metadata(), {"x": ((size//4,), 0, b"")})
        src = BytesIO(header)
        _, directory = Reader(src, headers_only=True).read(len(header)+size, 0)
        self.assertEqual(directory["x"].offset, len(header))
        self.assertLessEqual(src.tell(), len(header))
        with self.path.open("wb") as f:
            f.write(header)
            f.truncate(len(header)+size)
        meta, tensors = read_shards(self.path, headers_only=True)
        self.assertEqual(meta["general.architecture"], "qwen4exp")
        self.assertEqual(meta["qwen4exp.ple.layers"], (0,))
        self.assertEqual(tensors["x"].size, size)
        with self.assertRaisesRegex(ValueError, "small regular"):
            GGUF(self.path)
        self.path.write_bytes(header)
        with self.assertRaisesRegex(ValueError, "truncated tensor"):
            read_shards(self.path, headers_only=True)

    def test_bf16_is_directory_only(self):
        self.path.write_bytes(pack(metadata(), {"k": ((2, 3), 30, bytes(12))}))
        _, tensors = read_shards(self.path, headers_only=True)
        self.assertEqual(tensors["k"].size, 12)
        with self.assertRaisesRegex(ValueError, "unsupported type 30"):
            GGUF(self.path)

    def test_model_contract(self):
        self.path.write_bytes(tiny())
        file = GGUF(self.path)
        plan = Layout(file.meta)
        weights = plan.load(file)
        self.assertEqual(plan.recurrent, (True, False))
        self.assertFalse(weights["token_embd.weight"].flags.writeable)
        self.assertEqual(file.decoded_bytes, sum(t.nbytes for t in weights.values()))
        self.assertEqual(plan.state_bytes, 4*(9*256 + 3*768 + 2*128*128 + 2*64*32))
        with self.assertRaisesRegex(ValueError, "misshaped"):
            Layout(dict(file.meta, **{"qwen4exp.expert_count": 3})).load(file)
        with self.assertRaisesRegex(ValueError, "PLE"):
            Layout(dict(metadata(), **{"qwen4exp.ple.layers": (1,)}))

    def test_shards_and_quantized_rows(self):
        first = self.path.with_name("t-00001-of-00002.gguf")
        last = self.path.with_name("t-00002-of-00002.gguf")
        meta = {"split.count": 2, "split.tensors.count": 2, "split.no": 0}
        row = np.arange(-16, 16, dtype="i1")
        data = np.float16(0.25).tobytes() + row.tobytes()
        first.write_bytes(pack(meta, {"q": ((1, 32), 8, data)}))
        half = {"h": ((2,), 1, np.array([2, 3], "<f2").tobytes())}
        last.write_bytes(pack(meta, half))
        with self.assertRaisesRegex(ValueError, "split"):
            GGUF(first)
        with self.assertRaisesRegex(ValueError, "split"):
            read_shards(first, headers_only=True)
        meta["split.no"] = 1
        last.write_bytes(pack(meta, half))
        _, directory = read_shards(first, headers_only=True)
        self.assertEqual((directory["q"].shard, directory["h"].shard), (0, 1))
        self.assertEqual(directory["q"].shape, (1, 32))
        file = GGUF(first)
        self.assertEqual(file.stored_bytes, 38)
        np.testing.assert_array_equal(file.tensors["q"].decode()[0], row*0.25)
        np.testing.assert_array_equal(file.tensors["h"].decode(), [2, 3])

    def test_ple_hash_arrays_require_integers(self):
        for key in ("head_offsets", "head_vocab_sizes", "layer_multipliers"):
            meta = metadata()
            name = "qwen4exp.ple." + key
            meta[name] = tuple(float(x) for x in meta[name])
            self.path.write_bytes(pack(meta, {"x": ((1,), 0, bytes(4))}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "PLE"):
                Layout(GGUF(self.path).meta)

    def test_malformed_tensor_directory(self):
        for shape, kind, data in [((31,), 8, bytes(34)), ((0,), 0, b""),
                                  ((32,), 8, bytes(33)), ((1,), 99, b"")]:
            self.path.write_bytes(pack({}, {"x": (shape, kind, data)}))
            with self.assertRaises(ValueError):
                GGUF(self.path)
        self.path.write_bytes(pack({}, {"x": ((9,), 0, bytes(32)), "y": ((2,), 0, bytes(8))}))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            GGUF(self.path)

    def test_partial_or_noninteger_split(self):
        for meta in [{"split.no": 5}, {"split.count": 1, "split.no": 0},
                     {"split.count": True, "split.no": False, "split.tensors.count": 1.0}]:
            self.path.write_bytes(pack(meta, {"x": ((1,), 0, bytes(4))}))
            with self.assertRaisesRegex(ValueError, "split"):
                GGUF(self.path)
