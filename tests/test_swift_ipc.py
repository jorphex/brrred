"""Swift production frames, independent of GPU or model access."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
import json
import socket
import struct
from threading import Event
import time
import unittest
from unittest.mock import Mock

from src.chat_model import ChatRequest
from src.supervisor import _receive_op as operation
from src.hip.chat import END
from src.models.glimmer import frames
from src.models.glimmer.client import Production


def block(tag, width, *ids, ns=10):
    return struct.pack(f"<cIQ{len(ids)}I", tag, width, ns, *ids)


class SwiftFrameTest(unittest.TestCase):
    def test_wire(self):
        for row, seed, temp, p, presence in (({}, -1, 1, .95, 0),
                (dict(seed=2**32-1, temperature=.01, top_p=.001, presence_penalty=2), 2**32-1, .01, .001, 2)):
            request = ChatRequest([0, 248319], 262142, row, False)
            wire = frames.encode(request, family="swift")
            self.assertEqual(wire, struct.pack("<cIIqffIfII", b"S", 2, 262142, seed, temp, p, 6, presence, 0, 248319))
            self.assertEqual(frames.decode_swift(wire, 262142), frames.Prompt((0, 248319), 262142, 6))
            with self.assertRaises(ValueError):
                frames.decode(wire, 262142)
        for row in ({"depth": 4}, {"top_k": 64}):
            with self.assertRaises(ValueError):
                frames.encode(ChatRequest([1], 1, row, False), family="swift")

    def test_invalid_request(self):
        fields = [b"S", 1, 4, 0, 2, 1, 6, 2, 248319]
        pack = struct.Struct("<cIIqffIfI").pack
        wire = pack(*fields)
        self.assertEqual(frames.decode_swift(wire, 4).limit, 4)
        for body in (wire[:9], wire[:-1], wire + b"\0"):
            with self.assertRaises(ValueError):
                frames.decode_swift(body, 4)
        for limit in (3, 262144, True):
            with self.assertRaises(ValueError):
                frames.decode_swift(wire, limit)
        for index, bad in enumerate(((b"R",), (0, 2), (0, 262144), (-2, -1, 2**32), (0, 2.01, float("nan")),
                                     (0, 1.01, float("inf")), (4, 7), (-.1, 2.01, float("nan")), (248320,))):
            for value in bad:
                with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                    frames.decode_swift(pack(*fields[:index], value, *fields[index+1:]), 262143)
        for index, value in ((4, .8), (5, .9), (7, .1)):
            fields = [b"S", 1, 4, -1, 1, .95, 6, 0, 0]
            fields[index] = value
            with self.assertRaises(ValueError):
                frames.decode_swift(pack(*fields), 4)

    def test_tiles_and_draws(self):
        state = frames.SwiftProgress(frames.Prompt((1,) * 890, 10, 6))
        self.assertEqual(state.cached, 0)
        for body in (b"", block(b"P", 448), block(b"P", 441, 1), block(b"P", 441, ns=0)):
            with self.assertRaises(ValueError):
                state.accept(body)
        self.assertEqual(state.accept(block(b"P", 441)), ())
        self.assertEqual(state.accept(block(b"P", 448)), ())
        with self.assertRaises(ValueError):
            state.accept(block(b"P", 1))
        self.assertEqual(state.accept(block(b"P", 1, 200008)), (200008,))
        for body in (block(b"D", 8, 1), block(b"D", 7, *range(8)), block(b"D", 7),
                     block(b"D", 7, 248320), block(b"D", 7, END[0], 1),
                     block(b"D", 7, 1, ns=15_000_000_001), block(b"D", 7, 1) + b"\0"):
            with self.assertRaises(ValueError):
                state.accept(body)
        self.assertEqual(state.accept(block(b"D", 7, 248319, 2)), (248319, 2))
        self.assertEqual(state.accept(block(b"D", 7, *range(7))), tuple(range(7)))
        self.assertTrue(state.done)
        self.assertEqual(state.metrics(), dict(cached_tokens=0, pp=890e9/30, tg=9e9/20))

    def test_stops(self):
        for stop in END:
            state = frames.SwiftProgress(frames.Prompt((1,), 3, 6))
            state.accept(block(b"P", 1, 123))
            state.accept(block(b"D", 2, stop))
            self.assertTrue(state.done)
            with self.assertRaises(ValueError):
                state.accept(block(b"D", 1, 3))


FILES = {"weights.txt": "", "draft.txt": ""}


class SwiftClientTest(unittest.TestCase):
    def test_profile(self):
        for family, files, warm in (("swift", {"layout.txt": "", "draft.txt": ""}, False),
                                    ("swift", FILES, True), ("glimmer", FILES, False), ("x", FILES, False)):
            with self.assertRaises(RuntimeError):
                Production([], files, family=family, cache_generated=warm)

    def test_client(self):
        client = Production([], FILES, family="swift")
        control, peer = socket.socketpair()
        client.control = control
        client.child = Mock()
        client.child.poll.return_value = None
        request = ChatRequest([1], 3, {}, False)
        event = Event()

        def serve(cancel):
            deadline = time.monotonic() + 5
            command, channel = operation(peer)
            with channel:
                self.assertEqual(command, b"R")
                wire = frames.recv_frame(channel, deadline)
                self.assertEqual(frames.decode_swift(wire, 3), frames.Prompt((1,), 3, 6))
                frames.send_frame(channel, b"K" + frames.LENGTH.pack(0), deadline)
                frames.send_frame(channel, block(b"P", 1, 248319), deadline)
                if cancel:
                    self.assertEqual(frames.recv_frame(channel, deadline), b"C")
                else:
                    frames.send_frame(channel, block(b"D", 2, 2, 3), deadline)
                metrics = dict(cached_tokens=0, pp=1., tg=2., gpu_temp_c=70, free_vram_mib=5000, worker_pid=42)
                frames.send_frame(channel, b"M" + json.dumps(metrics).encode(), deadline)
                frames.send_frame(channel, b"C" if cancel else b"F", deadline)

        with control, peer, ThreadPoolExecutor(1) as pool:
            future = pool.submit(serve, True)
            tokens = client.tokens(request, event)
            self.assertEqual(next(tokens), 248319)
            event.set()
            with self.assertRaises(CancelledError):
                list(tokens)
            future.result(5)
            future = pool.submit(serve, False)
            self.assertEqual(list(client.tokens(request)), [248319, 2, 3])
            future.result(5)
            self.assertEqual(client.status()["cached_tokens"], 0)

    def test_false_cache_hit(self):
        client = Production([], FILES, family="swift")
        channel, peer = socket.socketpair()
        with channel, peer:
            frames.send_frame(peer, b"K" + frames.LENGTH.pack(1), time.monotonic() + 1)
            peer.shutdown(socket.SHUT_WR)
            with self.assertRaisesRegex(RuntimeError, "cache"):
                list(client._reply(channel, b"S", None))
