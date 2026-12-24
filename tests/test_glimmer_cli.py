from io import BytesIO
import unittest

from src.models.glimmer.cli import render, request


class FakeTokens:
    def encode(self, text, special):
        assert special is False
        return [ord(c) for c in text]

    def decode(self, ids):
        return bytes(ids)


class TestGlimmer(unittest.TestCase):
    def test_request(self):
        self.assertEqual(request({"text": "a", "seed": 42}, FakeTokens()), ("2 8 42 1 0.95 0 20 200000 97", 1))
        self.assertEqual(request({"ids": [1] * 160}, None)[1], 10)
        for row in ({"ids": [1], "seed": 42, "top_k": 21}, {"text": "a", "temperature": 1}, {"ids": [True]}, {"ids": [202048]},
                    {"ids": [1], "depth": 4}, {"ids": [1], "seed": 2**32 - 1},
                    {"ids": [1] * 193}, {"ids": [1], "limit": 10}):
            with self.assertRaises(ValueError):
                request(row, FakeTokens())
        for depth in (0, 4, 6):
            args = {"ids": [1] * 56, "depth": depth, "limit": 9}
            self.assertEqual(request(args, None, True)[1], 4)
            with self.assertRaises(ValueError):
                request({**args, "ids": [1] * 57}, None, True)

    def test_chat_request(self):
        row = {"ids": [1, 7], "seed": 42, "limit": 17, "top_k": 64}
        self.assertEqual(request(row, None, chat=True), ("2 17 42 1 0.95 0 64 1 7", 3))
        self.assertEqual(request({**row, "depth": 4}, None, draft=True, chat=True),
                         ("2 17 42 1 0.95 4 64 1 7", 3))
        for size, limit, gates in ((1, 1, 1), (16, 8, 1), (17, 9, 3), (2048, 65, 136), (1985, 128, 140),
                                   (3968, 128, 263), (4095, 1, 256), (8064, 128, 519), (8191, 1, 512),
                                   (8192, 1, 512), (8065, 128, 520), (16256, 128, 1031), (16383, 1, 1024),
                                   (16384, 1, 1024), (16257, 128, 1032), (32640, 128, 2055), (32767, 1, 2048)):
            for depth in (0, 4):
                args = {"ids": [1] * size, "limit": limit, "depth": depth}
                self.assertEqual(request(args, None, draft=bool(depth), chat=True)[1], gates)
        for size, limit in ((0, 1), (1, 0), (1, 129), (32768, 1), (32641, 128)):
            for depth in (0, 4):
                with self.assertRaises(ValueError):
                    request({"ids": [1] * size, "limit": limit, "depth": depth}, None, draft=bool(depth), chat=True)
        with self.assertRaises(ValueError):
            request({"text": "a"}, FakeTokens(), chat=True)
        with self.assertRaises(ValueError):
            request(row, None, draft=True, chat=True)
        with self.assertRaises(ValueError):
            request({**row, "depth": 6}, None, draft=True, chat=True)
        with self.assertRaises(ValueError):
            request({**row, "depth": 4}, None, chat=True)

    def test_chat_prefill_32(self):
        for size, limit, gates in ((1, 1, 1), (16, 8, 1), (17, 9, 3), (31, 1, 2), (32, 1, 1),
                                   (33, 1, 2), (48, 1, 2), (49, 1, 3), (63, 1, 3), (64, 1, 2),
                                   (2048, 65, 72), (1985, 128, 78), (3968, 128, 139), (4095, 1, 129),
                                   (8064, 128, 267), (8191, 1, 257), (16256, 128, 523), (16383, 1, 513),
                                   (16384, 1, 512), (16257, 128, 524), (32640, 128, 1035), (32767, 1, 1025)):
            for depth in (0, 4):
                row = {"ids": [1] * size, "limit": limit, "depth": depth}
                text, _ = request(row, None, draft=bool(depth), chat=True)
                self.assertEqual(request(row, None, draft=bool(depth), chat=True, prefill_chunk=32), (text, gates))
        for chat, chunk in ((False, 32), (True, 28), (True, 32.0), (True, 128)):
            with self.assertRaises(ValueError):
                request({"ids": [1]}, None, chat=chat, prefill_chunk=chunk)

    def test_chat_prefill_128(self):
        for size, gates in ((16, 1), (17, 2), (32, 1), (63, 3), (64, 1), (127, 4), (128, 1), (129, 2), (255, 5)):
            row = {"ids": [1] * size, "limit": 1, "depth": 4}
            self.assertEqual(request(row, None, draft=True, chat=True, prefill_chunk=128)[1], gates)
        for chat, chunk, depth in ((False, 128, 4), (True, 128.0, 4), (True, 128, 0)):
            with self.assertRaises(ValueError):
                request({"ids": [1], "depth": depth}, None, draft=True, chat=chat, prefill_chunk=chunk)
        with self.assertRaises(ValueError):
            request({"ids": [1] * 32768, "depth": 4}, None, draft=True, chat=True, prefill_chunk=32)

    def test_oversized_stream(self):
        too_long = [f"token 0 {i} 65" for i in range(10)] + ["finish 0 10 limit"]
        too_many = [line for i in range(13) for line in (f"token {i} 0 65", f"finish {i} 1 limit")]
        for lines, count in ((too_long, 9), (too_many, 12)):
            out = BytesIO()
            with self.assertRaises(ValueError):
                render([*lines, "Glimmer passed"], FakeTokens(), out)
            self.assertEqual(out.getvalue().count(b"A"), count)

    def test_stream(self):
        for stop in (200001, 200007, 200008):
            lines = ["token 0 0 195", "token 0 1 169", f"token 0 2 {stop}"]
            out = BytesIO()
            render([*lines, "finish 0 3 stop", "token 1 0 65", "finish 1 1 limit", "Glimmer passed"], FakeTokens(), out)
            self.assertEqual(out.getvalue(), "é\nA".encode())
            for bad in (["token 0 1 65"], [*lines, "token 0 3 1"], [*lines, "finish 0 3 limit"],
                        [*lines, "Glimmer passed"], [*lines, "finish 0 3 stop"]):
                with self.assertRaises(ValueError):
                    render(bad, FakeTokens(), BytesIO())
