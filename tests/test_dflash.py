from pathlib import Path
import tempfile
import unittest

import numpy as np
from tiny import draft_parts, pack, tiny

from src.core.generate import Session
from src.models.qwen4.dflash import Draft
from src.models.qwen4.model import Model


class DraftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.gguf"
            path.write_bytes(tiny(True, sparse=True))
            cls.target = Model(path)
            path.write_bytes(pack(*draft_parts(True)))
            cls.draft = Draft(path, cls.target)

    def test_draft_contract(self):
        meta, tensors = draft_parts()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.gguf"
            for key, value in (("dflash.target_layers", (1, 0)), ("dflash.block_size", 0),
                               ("dflash.target_layers", (False, True)), ("dflash.attention.causal", 1),
                               ("tokenizer.ggml.mask_token_id", 500),
                               ("tokenizer.ggml.tokens", ("wrong",))):
                path.write_bytes(pack({**meta, key: value}, tensors))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    Draft(path, self.target)
            tensors["fc.weight"] = tensors["blk.0.attn_q.weight"]
            path.write_bytes(pack(meta, tensors))
            with self.assertRaisesRegex(ValueError, "fc.weight"):
                Draft(path, self.target)

    def test_causal_window(self):
        features = np.random.default_rng(9).normal(size=(13, 2, 64)).astype("f4")
        trace = {}
        full = self.draft.propose(features, 42, 7, trace=trace)
        features[:-7] *= -1
        short = {}
        self.assertEqual(self.draft.propose(features, 42, 3, trace=short), full[:3])
        np.testing.assert_array_equal(short["result_output"], trace["result_output"][:4])
        for depth in (0, 8):
            with self.assertRaises(ValueError):
                self.draft.propose(features, 42, depth)

    def test_accept_correct_cancel_and_resume(self):
        # Seed 217 accepts the first proposal for this prefix and rejects the second.
        base = Session(self.target, 217)
        assisted = Session(self.target, 217, drafter=self.draft)
        for session in (base, assisted):
            session.prefill([7])
        before = assisted.snapshot()
        with self.assertRaises(InterruptedError):
            assisted.generate(8, cancelled=iter([False, False, True]).__next__)
        self.assertEqual(assisted.state.history, [7])
        np.testing.assert_array_equal(assisted.state.features, before.state.features)
        expected = base.generate(8)
        got = assisted.generate(8)
        self.assertEqual((got.accepted, got.proposed), (1, 21))
        self.assertEqual(got.ids, expected.ids)
        self.assertEqual(before.generate(8), got)
        replay = Session(self.target, 217, drafter=self.draft)
        replay.prefill([7, *got.ids])
        np.testing.assert_array_equal(assisted.state.features, replay.state.features)
        for key in base.state.buffers:
            np.testing.assert_array_equal(base.state.buffers[key], assisted.state.buffers[key])
        self.assertEqual(assisted.generate(5).ids, base.generate(5).ids)

    def test_limits_and_eos(self):
        for depth in (0, 8, True):
            with self.assertRaises(ValueError):
                Session(self.target, drafter=self.draft, depth=depth)
        with self.assertRaises(ValueError):
            Session(self.target, depth=3)
        session = Session(self.target, drafter=self.draft)
        session.prefill([1]*62)
        with self.assertRaises(ValueError):
            session.generate(3)
        with self.assertRaises(ValueError):
            session.generate(2, draft=(1,))
        self.assertEqual(session.generate(2).proposed, 1)
        self.assertEqual(len(session.state.history), 64)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "f32.gguf"
            path.write_bytes(tiny())
            target = Model(path)
            with self.assertRaises(ValueError):
                Session(target, drafter=self.draft)
            path.write_bytes(pack(*draft_parts()))
            session = Session(target, 42, drafter=Draft(path, target))
            session.prefill([38])
            result = session.generate(12)
            self.assertEqual((result.ids, result.stop, result.proposed), ((129, 262), "eos", 6))
            with self.assertRaises(ValueError):
                session.generate(1)
