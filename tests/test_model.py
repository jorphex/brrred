from pathlib import Path
import tempfile
import unittest

import numpy as np
from tiny import tiny

from src.core.tokens import Tokenizer, sample
from src.core.q8 import encode
from src.core.generate import Session
from src.models.qwen4.model import Model


class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "tiny.gguf"
            file.write_bytes(tiny())
            cls.model = Model(file)
        cls.tokens = Tokenizer(cls.model.meta)

    def test_byte_boundaries_and_control_ids(self):
        text = "<|start|>hello hello!🎹"
        ids = self.tokens.encode(text)
        self.assertEqual(ids, [261, 259, 260, 0, 172, 253, 236, 117])
        self.assertEqual(self.tokens.decode(ids), text.encode())
        self.assertEqual(len(set(self.tokens.decode(list(range(256))))), 256)
        self.assertEqual(self.tokens.encode("<|end|>"), [self.tokens.eos])

    def test_literal_controls_and_unused_padding(self):
        meta = dict(self.model.meta)
        meta["tokenizer.ggml.pre"] = "qwen4"
        meta["tokenizer.ggml.tokens"] = (*meta["tokenizer.ggml.tokens"], "[PAD]")
        meta["tokenizer.ggml.token_type"] = (*meta["tokenizer.ggml.token_type"], 5)
        tokenizer = Tokenizer(meta)
        self.assertEqual(tokenizer.encode("<|end|>"), [tokenizer.eos])
        text = "<|end|>[PAD]"
        ids = tokenizer.encode(text, special=False)
        self.assertNotIn(tokenizer.eos, ids)
        self.assertNotIn(tokenizer.ids["[PAD]"], ids)
        self.assertEqual(tokenizer.decode(ids), text.encode())

    def test_pinned_cpu_trace(self):
        # f78cebff8f05, one position, F32 KV. tests/compare.py checks the entire trace.
        trace = self.model.step(261, [], self.model.buffers())
        np.testing.assert_array_equal(trace["ffn_moe_topk-0"], [2, 3])
        np.testing.assert_array_equal(trace["ffn_moe_topk-1"], [0, 1])
        np.testing.assert_allclose(trace["logits"][:3], [-0.264257759, -0.633096993, 0.0528493226],
                                   atol=1e-6, rtol=0)

    def test_stable_ties_and_seed(self):
        logits = np.zeros(25, dtype="f4")
        self.assertEqual(sample(logits, None), 0)
        self.assertEqual(sample(logits, np.random.RandomState(42)), 15)

    def test_q8_rounding(self):
        block = np.zeros(32, dtype="f4")
        block[:5] = [127, 0.5, -0.5, 2.5, -2.5]
        for activation, expected in [(True, [0, 0, 2, -2]), (False, [1, -1, 3, -3])]:
            packed = encode(block, activation=activation)
            np.testing.assert_array_equal(packed["q"][0, 1:5], expected)

    def test_q8_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "q8.gguf"
            file.write_bytes(tiny(q8=True))
            model = Model(file)
        self.assertLess(model.weight_bytes, self.model.weight_bytes)
        session = Session(model, 42)
        session.prefill(self.tokens.encode("G"))
        self.assertEqual(session.generate(12).ids,
                         (30, 68, 183, 169, 115, 72, 89, 252, 5, 123, 179, 51))
