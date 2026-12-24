import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tiny import tiny
from src.core.gguf import GGUF
from src.core.tokens import Tokenizer
from src.hip.cli import main, render, request


class SwiftCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "tiny.gguf"
            path.write_bytes(tiny())
            cls.tok = Tokenizer(GGUF(path).meta)

    def test_context(self):
        for n in (96, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768):
            chunk = 14 if n > 4096 else None
            for draft in (False, True):
                ids = [0] * (n-7-int(draft))
                request({"ids": ids}, self.tok, context=n, speculative=draft, prefill_chunk=chunk)
                with self.assertRaises(ValueError):
                    request({"ids": ids+[0]}, self.tok, context=n, speculative=draft, prefill_chunk=chunk)
        for n in (0, 64, 97, 128.0, 2052, 12288, 16385):
            with self.assertRaises(ValueError):
                request({"ids": [0]}, self.tok, context=n)

    def test_long_context(self):
        for context in (8192, 16384, 32768):
            with tempfile.TemporaryDirectory() as root:
                out = Path(root) / "run"
                args = ["swift", "model", "--prepare", str(out), "--context", str(context)]
                for chunk in (None, 1, 7, 28):
                    with self.assertRaises(ValueError):
                        request({"ids": [0]}, self.tok, context=context, prefill_chunk=chunk)
                    flags = ["--prefill-chunk", str(chunk)] if chunk else []
                    with patch("sys.argv", args + flags), patch("sys.stderr"), self.assertRaises(SystemExit):
                        main()
                batch = json.dumps({"ids": [100000] * context, "limit": 1}) + "\n"
                with (patch("sys.argv", [*args, "--prefill-chunk", "14"]),
                      patch("sys.stdin", io.TextIOWrapper(io.BytesIO(batch.encode()))),
                      patch("src.hip.cli.read_shards", return_value=[{}]),
                      patch("src.hip.cli.SwiftTokenizer") as tokenizer,
                      patch("src.hip.cli.write_index") as write_index):
                    tokenizer.return_value.pieces = range(248320)
                    main()
                self.assertTrue(write_index.call_args.kwargs["indexed"])
                self.assertEqual((out / "context.txt").read_text(), f"{context} 14\n")
                self.assertTrue((out / "requests.txt").read_text().startswith(f"1\n{context} 1 -1 100000 "))

    def test_prefill_chunk_28(self):
        for context, chunk in ((None, 28), (2048, 28), (4096, 27)):
            with self.assertRaises(ValueError):
                request({"ids": [0]}, self.tok, context=context, prefill_chunk=chunk)
        request({"ids": [0]*513}, self.tok, context=4096, prefill_chunk=14)

        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "run"
            args = ["swift", "model", "--prepare", str(out), "--prefill-chunk", "28", "--context"]
            with patch("sys.argv", [*args, "2048"]), patch("sys.stderr", io.StringIO()) as err:
                with self.assertRaises(SystemExit):
                    main()
                self.assertIn("--prefill-chunk 28 requires --context 4096", err.getvalue())
            with (patch("sys.argv", [*args, "4096"]), patch("src.hip.cli.read_shards", return_value=[{}]),
                  patch("src.hip.cli.SwiftTokenizer", return_value=self.tok), patch("src.hip.cli.write_index")):
                for n in (4090, 4089):
                    batch = '{"ids":[0]}\n' + json.dumps({"ids": [0]*n})
                    with patch("sys.stdin", io.TextIOWrapper(io.BytesIO(batch.encode()))):
                        if n == 4090:
                            with self.assertRaisesRegex(ValueError, "context exceeded"):
                                main()
                            self.assertFalse(out.exists())
                        else:
                            main()
            self.assertEqual((out / "context.txt").read_text(), "4096 28\n")
            self.assertTrue((out / "requests.txt").read_text().startswith("2\n1 8 -1 0\n4089 8 -1 "))

    def test_request(self):
        self.assertEqual(request({"ids": [0], "limit": 96, "seed": 0}, self.tok), "1 96 0 0")
        self.assertEqual(request({"text": "hello"}, self.tok), "1 8 -1 259")
        for bad in ({"ids": []}, {"ids": [True]}, {"ids": [0]*90}, {"ids": [1], "limit": 0},
                    {"ids": [-1]}, {"text": "hi", "seed": 2**32}, {"text": "hi", "ids": [1]}):
            with self.assertRaises(ValueError):
                request(bad, self.tok)

    def test_draft_budget(self):
        row = {"ids": [0]*56, "limit": 8}
        self.assertEqual(request(row, self.tok, speculative=True), request(row, self.tok))
        row["limit"] = 9
        with self.assertRaises(ValueError):
            request(row, self.tok, speculative=True)

    def test_stream(self):
        stream = ["token 0 0 172", "token 0 1 253", "token 0 2 236", "token 0 3 117",
                  "token 0 4 248046", "token 1 0 259", "replay passed"]
        out = io.BytesIO()
        render(iter(stream), self.tok, out)
        self.assertEqual(out.getvalue(), "🎹\nhello".encode())
        for bad in (stream[:-1], stream[1:], [*stream[:5], "token 0 5 259", "replay passed"],
                    ["token 0 0 -1", "replay passed"], ["replay passed"]):
            with self.assertRaises(ValueError):
                render(bad, self.tok, io.BytesIO())

    def test_sampling(self):
        r = {"ids": [0], "seed": 0}
        self.assertEqual(request(dict(r, sampling="non-thinking"), self.tok), "s 0.7 0.8 1.5 1 8 0 0")
        self.assertEqual(request(dict(r, temperature=.3, top_p=1), self.tok), "s 0.3 1 0 1 8 0 0")
        for params in ({"sampling": "non-thinking", "seed": -1}, {"sampling": "thinking", "temperature": 1},
                       {"sampling": "other"}, {"temperature": 0}, {"top_p": float("nan")},
                       {"presence_penalty": -1}, {"presence_penalty": 1e-100},
                       {"temperature": True}, {"top_p": 1.01}):
            with self.assertRaises(ValueError):
                request(r | params, self.tok)
        with self.assertRaises(ValueError):
            request({"messages": [], "seed": 1, "thinking": True, "sampling": "non-thinking"}, self.tok)
