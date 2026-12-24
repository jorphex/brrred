"""Reduced DeepSeek graph, cache ownership and fixture boundaries."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.core.generate import Session
from src.models.deepseek.layout import BLOCK_SIZE, CONTEXT, WINDOW
from src.models.deepseek.model import Model, PADDED
from tiny import pack
from tiny_deepseek import parts


class DeepSeekTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"tiny.gguf"
            path.write_bytes(pack(*parts()))
            cls.model = Model(path)

    def test_layout(self):
        meta, tensors = parts()
        bad = "blk.3.indexer.attn_k.weight"
        shape, _, data = tensors[bad]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"bad.gguf"
            for metadata, weights in (
                (meta | {"deepseek41.attention.kv_source_layers": (1, 4)}, tensors),
                (meta | {"deepseek41.expert_weights_norm": 1}, tensors),
                (meta, tensors | {bad: ((16, 64), 0, data)}),
                (meta, tensors | {bad: (shape, 1, data[:len(data)//2])}),
                (meta, tensors | {bad: (shape, 0, np.float32(np.nan).tobytes()+data[4:])}),
            ):
                path.write_bytes(pack(metadata, weights))
                with self.assertRaises(ValueError):
                    Model(path)

    def test_q8(self):
        meta, tensors = parts(True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"q8.gguf"
            path.write_bytes(pack(meta, tensors))
            session = Session(Model(path), 42)
            session.prefill(session.tokenizer.encode("["))
            branch = session.snapshot()
            result = session.generate(12)
            self.assertEqual(result.ids, (217, 142, 119, 150, 262))
            self.assertEqual(result.stop, "eos")
            self.assertEqual(branch.generate(12), result)

            gate = "blk.1.engram_gate.weight"
            shape, _, _ = tensors[gate]
            bad = "blk.1.ffn_gate_exps.weight"
            dims, _, data = tensors[bad]
            for replacement in ({gate: (shape, 8, bytes(4*34))},
                                {bad: (dims, 8, np.float16(np.nan).tobytes()+data[2:])}):
                path.write_bytes(pack(meta, tensors | replacement))
                with self.assertRaises(ValueError):
                    Model(path)

    def test_mixed_replay_and_scales(self):
        meta, tensors = parts(mixed=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"mixed.gguf"
            path.write_bytes(pack(meta, tensors))
            session = Session(Model(path), 42)
            session.prefill(session.tokenizer.encode("B"))
            branch = session.snapshot()
            result = session.generate(12)
            self.assertEqual(result.ids, (25, 150, 89, 86, 15, 82, 155, 262))
            self.assertEqual(result.stop, "eos")
            self.assertEqual(branch.generate(12), result)
            for suffix in ("gate_exps", "down_exps", "up_shexp"):
                name = f"blk.1.ffn_{suffix}.weight"
                dims, kind, data = tensors[name]
                pos = 208 if kind == 14 else 0
                bad = data[:pos]+np.float16(np.nan).tobytes()+data[pos+2:]
                path.write_bytes(pack(meta, tensors | {name: (dims, kind, bad)}))
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    Model(path)

    def test_visibility(self):
        state = self.model.buffers()
        tokens = list(range(20))
        rescored = False
        for pos, token in enumerate(tokens):
            trace = self.model.step(token, tokens[:pos], state)
            raw = list(range(max(0, pos+1-WINDOW), pos+1))
            pair = trace["selected-1"]
            np.testing.assert_array_equal(pair, trace["selected-2"])
            np.testing.assert_array_equal(pair[:len(raw)], raw)
            completed = (pos+1)//2
            rows = pair[len(raw):]-PADDED
            self.assertEqual(len(rows), min(2, completed))
            self.assertTrue(all(0 <= row < completed for row in rows))
            blocks = trace["blocks-4"]
            self.assertIn(pos//BLOCK_SIZE, blocks)
            final = trace["selected-4"][len(raw):]-PADDED
            self.assertTrue(all(row//BLOCK_SIZE in blocks for row in final))
            rescored |= not np.array_equal(trace["selected-3"], trace["selected-4"])
        self.assertTrue(rescored)

    def test_replay(self):
        ids = list(range(17))
        full = Session(self.model, 42)
        full.prefill(ids)
        chunked = Session(self.model, 42)
        chunked.prefill(ids[:9])
        branch = chunked.snapshot()
        chunked.prefill(ids[9:])
        branch.prefill([55, 56])
        for k, buffer in full.state.buffers.items():
            self.assertEqual(chunked.state.buffers[k].tobytes(), buffer.tobytes())
        self.assertEqual(chunked.state.logits.tobytes(), full.state.logits.tobytes())
        retry = chunked.snapshot()
        with self.assertRaises(InterruptedError):
            chunked.generate(8, cancelled=lambda: True)
        expected = full.generate(8)
        self.assertEqual(chunked.generate(8), expected)
        self.assertEqual(retry.generate(8), expected)

    def test_boundaries(self):
        session = Session(self.model)
        with self.assertRaises(ValueError):
            session.prefill([7, -1])
        self.assertFalse(session.state.history)
        session.prefill(list(range(CONTEXT)))
        with self.assertRaises(ValueError):
            session.generate(1)
