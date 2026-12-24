"""Production Glimmer options without a server or native worker."""
from io import StringIO
from itertools import product
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from src.serve import SupervisedModel, main


class ProductionOptions(unittest.TestCase):
    def setUp(self):
        exe = "/usr/bin/true"
        gpu = "0000:03:00.0"
        args = ["glimmer", exe, "--binary", exe, "--supervisor", exe, "--draft", exe, "--gpus", gpu,
                "--serve-production"]
        base = [exe, "glimmer-production", exe, exe, exe, "--gpus", gpu, "--max-output-tokens", "16384"]
        self.enterContext(patch("src.serve.target", return_value=("52 rows", {})))
        self.enterContext(patch("src.serve.draft_layout", return_value="5"))
        self.enterContext(patch("src.serve.GlimmerTokenizer"))
        self.enterContext(patch("src.serve.uvicorn.run"))
        self.app = self.enterContext(patch("src.serve.create_app"))
        self.args = args
        self.base = base

    def test_sample_depth(self):
        messages = [dict(role="user", content="Hi")]
        for depth in (None, 4, 5, 6, 7):
            with self.subTest(depth=depth), patch.dict(os.environ, ENGINE_API_KEY="key"):
                main(self.args + ([] if depth is None else ["--sample-depth", str(depth)]))
                model = self.app.call_args.args[0]
                model.tokenizer.chat.return_value = [1, 2]
                sampled = model.prepare(dict(messages=messages, temperature=1, seed=42))
                greedy = model.prepare(dict(messages=messages, temperature=0))
                self.assertEqual(sampled.row["depth"], depth or 4)
                self.assertEqual(greedy.row["depth"], 7)
        exe = Path("/usr/bin/true")
        for depth in (0, 3, 8, True, 4.0):
            with self.subTest(depth=depth), self.assertRaisesRegex(ValueError, "depth"):
                SupervisedModel("glimmer", exe, exe, exe, exe, production=True, gpus="0000:03:00.0", sample_depth=depth)

    def test_supervisor_command(self):
        cases = product(([], ["--cache-generated"]), ([], ["--checkpoint-step", "4096"]), (None, 1, 2, 3, 4))
        for flag, checkpoint, count in cases:
            slots = [] if count is None else ["--cache-slots", str(count)]
            with self.subTest(options=flag + slots + checkpoint), patch.dict(os.environ, ENGINE_API_KEY="key"):
                main(self.args + flag + slots + checkpoint)
                command = self.app.call_args.args[0].session.command
                self.assertEqual(list(map(str, command)), self.base + checkpoint + ([] if count == 1 else slots) + flag)

    def test_production_only(self):
        options = (["--sample-depth", "4"], ["--cache-generated"], ["--cache-slots", "1"], ["--cache-slots", "2"])
        for family, option in product(("glimmer", "swift"), options):
            with self.subTest(family=family, option=option), patch("sys.stderr", new_callable=StringIO) as error:
                with self.assertRaises(SystemExit):
                    main([family, "model", "--binary", "binary", "--supervisor", "supervisor", *option])
                self.assertIn(f"{option[0]} requires --serve-production", error.getvalue())
        exe = Path("/usr/bin/true")
        with self.assertRaisesRegex(ValueError, "slots"):
            SupervisedModel("glimmer", exe, exe, exe, exe, resident=True, cache_slots=2)
        with self.assertRaisesRegex(ValueError, "generated"):
            SupervisedModel("glimmer", exe, exe, exe, exe, resident=True, cache_generated=True)
        with self.assertRaisesRegex(ValueError, "generated"):
            SupervisedModel("glimmer", exe, exe, exe, exe, production=True, gpus="0000:03:00.0", cache_generated=1)

    def test_invalid_cache_slots(self):
        exe = Path("/usr/bin/true")
        for count in (0, 5, True, 2.0, "2"):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "slots"):
                SupervisedModel("glimmer", exe, exe, exe, exe, production=True, gpus="0000:03:00.0", cache_slots=count)
        for count in ("0", "5"):
            with self.subTest(count=count), patch("sys.stderr", new_callable=StringIO) as error:
                with self.assertRaises(SystemExit):
                    main(["glimmer", "model", "--binary", "bin", "--supervisor", "sup", "--cache-slots", count])
                self.assertIn("--cache-slots: invalid choice", error.getvalue())
