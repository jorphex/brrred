import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import reference as ref  # noqa: E402
from benchmarks.rounds import analyze  # noqa: E402


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = Namespace(command="capture", port=1234, model=root / "m-00001-of-00002.gguf",
                              run_info=root / "info", prompt=root / "prompt", draft=None,
                              tokens=3, temperature=0, seed=7, warm=False, repeat=2,
                              output=root / "capture")
        self.args.prompt.write_bytes(b"test\r\n")
        self.args.model.write_bytes(b"part 1")
        self.served_model = self.args.model
        self.shard = root / "m-00002-of-00002.gguf"
        self.shard.write_bytes(b"part 2")
        self.args.run_info.write_text(json.dumps(dict(rng="test", devices=["CPU"],
                                                      runtime="test", build_flags="test",
                                                      cache="one slot")))
        settings = ref.options(3, 0, 7, False)
        settings.update({"samplers": ["top_k"], "speculative.types": "none"})
        self.ids = [1, 2]
        self.reply = dict(tokens=[3, 4, 5], content="abc", stop=True, truncated=False,
                          stop_type="limit", stopping_word="", tokens_evaluated=2,
                          tokens_predicted=3, generation_settings=settings,
                          timings=dict(prompt_n=2, cache_n=0, predicted_n=3,
                                       prompt_ms=5, predicted_ms=20))
        stub = patch.object(ref, "request", self.request)
        stub.start()
        self.addCleanup(stub.stop)

    def request(self, port, path, body=None):
        if path == "/props":
            return dict(model_path=str(self.served_model), model_ftype="test", bos_token="<",
                        eos_token=">", chat_template="test", build_info="test",
                        default_generation_settings=dict(n_ctx=32), endpoint_metrics=False)
        if path == "/tokenize":
            self.assertEqual(body["content"], "test\r\n")
            return dict(tokens=self.ids)
        self.assertEqual(path, "/completion")
        self.assertEqual(body["prompt"], self.ids)
        return self.reply

    def capture(self):
        ref.run(self.args)
        self.args.command = "replay"
        self.args.reference = self.args.output
        self.args.output = self.args.output.with_name("replay")
        return json.loads(self.args.reference.read_bytes())

    def test_rates_and_no_overwrite(self):
        report = self.capture()
        self.assertEqual(report["median"]["prefill_tps"], 400)
        self.assertEqual(report["median"]["decode_tps"], 100)
        self.assertEqual(len(report["trials"]), 2)
        ref.run(self.args)
        with self.assertRaisesRegex(ValueError, "already exists"):
            ref.run(self.args)

    def test_same_text_different_ids(self):
        self.capture()
        self.reply["tokens"][1] = 7
        with self.assertRaisesRegex(ValueError, r"output\[1\] at position 3 expected 4, got 7"):
            ref.run(self.args)
        self.assertFalse(self.args.output.exists())

    def test_prompt_or_weight_drift(self):
        alias = self.served_model.with_name("alias.gguf")
        alias.symlink_to(self.served_model)
        self.args.model = alias
        self.assertEqual(len(self.capture()["model"]["sha256"]), 2)
        self.ids[0] = 8
        with self.assertRaisesRegex(ValueError, r"input\[0\]"):
            ref.run(self.args)
        self.shard.write_bytes(b"new")
        with self.assertRaisesRegex(ValueError, "model"):
            ref.run(self.args)

    def test_stop_and_sampler_drift(self):
        self.capture()
        self.reply["stop_type"] = "eos"
        with self.assertRaisesRegex(ValueError, "stop_type"):
            ref.run(self.args)
        self.reply["stop_type"] = "limit"
        self.reply["generation_settings"]["samplers"] = ["temperature"]
        with self.assertRaisesRegex(ValueError, "samplers"):
            ref.run(self.args)

    def test_invalid_results_never_publish(self):
        for key, value in (("tokens_predicted", 2), ("truncated", True), ("tokens", [True])):
            with self.subTest(key=key), patch.dict(self.reply, {key: value}):
                with self.assertRaises(ValueError):
                    ref.run(self.args)
        self.args.warm = True
        with self.assertRaisesRegex(ValueError, "cache state"):
            ref.run(self.args)
        self.assertFalse(self.args.output.exists())

    def test_early_eos_has_no_decode_rate(self):
        self.reply.update(stop_type="eos", tokens=[3], tokens_predicted=1)
        self.reply["timings"].update(predicted_n=1, predicted_ms=0)
        self.assertNotIn("decode_tps", self.capture()["median"])

    def test_verification_rounds(self):
        counters = dict(tokens_predicted_total=3, spec_decode_num_draft_tokens_total=2,
                        spec_decode_num_accepted_tokens_total=0, spec_decode_num_drafts_total=1)
        self.reply["generation_settings"]["speculative.types"] = "draft-dflash2"
        report = dict(result=self.reply, options={"cache_prompt": True}, trials=[dict(counters=counters)])
        log = ["I ENGINE_STEP 1 6 2 1 0 2 500 500 0 0",
               "0.00.01 I ENGINE_STEP 2 6 2 0 0 0 4 3 2 1",
               "I ENGINE_STEP 2 6 0 1 0 1 0 8 2 0",
               "I ENGINE_STEP 2 6 0 0 0 1 0 3 1 1"]
        result = analyze(report, log)
        self.assertEqual(result["largest_host_phase"], "decode_us")
        self.assertEqual(result["us_per_emitted"]["decode_us"], 7)
        self.assertEqual([r["us"] for r in result["requests"][0]["rounds"]], [20, 5])
        for bad in (log[1:], log[:-1], log + log[-1:], [s.replace("2 6 ", "2 5 ") for s in log]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze(report, bad)
        counters["spec_decode_num_drafts_total"] += 1
        with self.assertRaisesRegex(ValueError, "verified"):
            analyze(report, log)

    def test_metrics_interference(self):
        before = {"tokens_predicted_total": 8}
        after = {"tokens_predicted_total": 11, 'accepted{position="0"}': 1}
        self.assertEqual(ref.delta(before, after, 3)['accepted{position="0"}'], 1)
        with self.assertRaisesRegex(ValueError, "other requests"):
            ref.delta(before, after, 2)
