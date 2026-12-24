from pathlib import Path
import tempfile
import unittest

import numpy as np
from tiny import tiny

from src.core.generate import Session
from src.models.qwen4.model import Model


class TransactionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.gguf"
            path.write_bytes(tiny())
            cls.model = Model(path)

    def setUp(self):
        self.base = Session(self.model, 42)
        self.ids = self.base.tokenizer.encode("<|start|>hello hello!🎹")
        self.base.prefill(self.ids)

    def same_state(self, a, b):
        self.assertEqual(a.history, b.history)
        self.assertEqual(a.finished, b.finished)
        np.testing.assert_array_equal(a.logits, b.logits)
        for key in a.buffers:
            np.testing.assert_array_equal(a.buffers[key], b.buffers[key])
        if a.rng is not None:
            for x, y in zip(a.rng.get_state(), b.rng.get_state()):
                np.testing.assert_array_equal(x, y)

    def test_chunked_prefill(self):
        stream = Session(self.model, 42)
        for part in (self.ids[:1], self.ids[1:5], self.ids[5:]):
            stream.prefill(part)
        self.same_state(stream.state, self.base.state)
        self.assertEqual(stream.generate(12).ids,
                         (61, 119, 10, 67, 189, 226, 152, 56, 23, 194, 176, 144))

    def test_sparse_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sparse.gguf"
            path.write_bytes(tiny(sparse=True, context=512))
            model = Model(path)
        full = Session(model, 42)
        chunked = Session(model, 42)
        prompt = [(i*17+5) % 256 for i in range(500)]
        full.prefill(prompt)
        chunked.prefill(prompt[:257])
        checkpoint = chunked.snapshot()
        chunked.prefill([5, 6, 7])
        for i in range(257, len(prompt), 17):
            checkpoint.prefill(prompt[i:i+17])
        self.same_state(full.state, checkpoint.state)
        self.assertEqual(full.generate(12), checkpoint.generate(12))
        self.same_state(full.state, checkpoint.state)

    def test_verified_continuations(self):
        for seed in (None, 42):
            original = Session(self.model, seed)
            original.prefill(self.ids)
            target = original.snapshot()
            truth = target.generate(8).ids
            for accepted in (0, 2, 4):
                branch = original.snapshot()
                draft = list(truth[:4])
                if accepted < len(draft):
                    draft[accepted] = (draft[accepted] + 1) % self.model.layout.vocab
                result = branch.generate(8, draft)
                self.assertEqual(result.accepted, accepted)
                self.assertEqual(result.proposed, len(draft))
                self.assertEqual(result.stop, "correction" if accepted < 4 else "bonus")
                self.assertEqual(result.ids, truth[:accepted+1])
                self.assertEqual(branch.generate(7-accepted).ids, truth[accepted+1:])
                self.same_state(branch.state, target.state)
            capped = original.generate(4, truth[:4])
            self.assertEqual((capped.stop, capped.accepted), ("limit", 4))

    def test_cancel_and_retry(self):
        snapshot = self.base.snapshot()
        with self.assertRaises(InterruptedError):
            self.base.generate(5, cancelled=iter([False, False, True]).__next__)
        with self.assertRaises(ValueError):
            self.base.prefill([0, -1])
        self.same_state(snapshot.state, self.base.state)
        self.assertEqual(self.base.generate(5), snapshot.generate(5))
        self.same_state(snapshot.state, self.base.state)

    def test_context_and_eos(self):
        session = Session(self.model, 42)
        session.prefill(session.tokenizer.encode("G"))
        result = session.generate(12, (129, 262, 3))
        self.assertEqual((result.ids, result.stop, result.accepted), ((129, 262), "eos", 2))
        with self.assertRaises(ValueError):
            session.generate(1)
        self.base.prefill([0] * (self.model.layout.context - len(self.ids)))
        with self.assertRaises(ValueError):
            self.base.generate(1)
