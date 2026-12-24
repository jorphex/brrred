"""One Swift prefill anchor. The supervisor passes no previous prompt after native C."""

import json
import socket
import time
import unittest

from src.chat_model import ChatRequest
from src.models.glimmer.client import Production
from src.models.glimmer.frames import BLOCK, LENGTH, Prompt, SwiftProgress, encode, send_frame


def prompt(n):
    return Prompt((1,) * n, 1, 6)


class SwiftAnchorTest(unittest.TestCase):
    def test_one_nonfinal_anchor(self):
        for n, expected in ((440, 0), (441, 0), (442, 441), (889, 441), (890, 889), (1337, 889), (1338, 1337)):
            with self.subTest(n=n):
                self.assertEqual(SwiftProgress(prompt(2000), prompt(n)).cached, expected)
        previous = prompt(890)
        for n in (442, 888, 889):
            # There is no earlier 441-row snapshot to fall back to.
            self.assertEqual(SwiftProgress(prompt(n), previous).cached, 0)
        for pos, expected in ((0, 0), (441, 0), (888, 0), (889, 889)):
            current = Prompt((1,) * pos + (2,) + (1,) * (889-pos), 2, 6)
            self.assertEqual(SwiftProgress(current, previous).cached, expected)
        self.assertEqual(SwiftProgress(previous, None).cached, 0)

    def test_resume(self):
        state = SwiftProgress(prompt(890), prompt(889))
        self.assertEqual((state.pos, state.cached), (441, 441))
        with self.assertRaises(ValueError):
            state.accept(BLOCK.pack(b"P", 441, 10))
        state.accept(BLOCK.pack(b"P", 448, 10))
        self.assertEqual(state.accept(BLOCK.pack(b"P", 1, 10) + LENGTH.pack(1)), (1,))
        self.assertTrue(state.done)
        self.assertEqual(state.metrics(), dict(cached_tokens=441, pp=449e9/20, tg=0.))

    def test_client_cache_record(self):
        client = Production([], {"weights.txt": "", "draft.txt": ""}, family="swift")
        for cached in (440, 442, 448, 888, 889, 1337, 441):
            with self.subTest(cached=cached):
                channel, peer = socket.socketpair()
                with channel, peer:
                    deadline = time.monotonic() + 2
                    wire = encode(ChatRequest([1] * 889, 1, {}, False), "swift")
                    send_frame(peer, b"K" + LENGTH.pack(cached), deadline)
                    if cached != 441:
                        peer.shutdown(socket.SHUT_WR)
                        with self.assertRaisesRegex(RuntimeError, "cache"):
                            list(client._reply(channel, wire, None))
                        continue
                    send_frame(peer, BLOCK.pack(b"P", 448, 1) + LENGTH.pack(5), deadline)
                    metrics = dict(cached_tokens=441, pp=1., tg=0., gpu_temp_c=70, free_vram_mib=5000, worker_pid=42)
                    send_frame(peer, b"M" + json.dumps(metrics).encode(), deadline)
                    send_frame(peer, b"F", deadline)
                    peer.shutdown(socket.SHUT_WR)
                    self.assertEqual(list(client._reply(channel, wire, None)), [5])
                    self.assertEqual(client.metrics["cached_tokens"], cached)
