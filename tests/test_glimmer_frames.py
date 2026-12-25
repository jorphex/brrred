import fcntl
import os
import resource
import socket
import subprocess
from threading import Thread
import time
import unittest

from src.chat_model import ChatRequest
from src.models.glimmer.frames import HEADER, LENGTH, MAX_BODY, decode, encode, recv_frame, send_frame


class FrameTest(unittest.TestCase):
    def setUp(self):
        s, t = socket.socketpair()
        self.sender = self.enterContext(s)
        self.reader = self.enterContext(t)
        self.deadline = time.monotonic() + 5

    def test_largest_prompt(self):
        ids = [202047] * 262143
        wire = encode(ChatRequest(ids, 1, dict(depth=7), True))
        self.assertEqual(len(wire), MAX_BODY)
        self.sender.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        writer = Thread(target=send_frame, args=(self.sender, wire, self.deadline))
        writer.start()
        received = recv_frame(self.reader, self.deadline)
        writer.join(5)
        self.assertFalse(writer.is_alive())
        self.assertEqual(wire, received)
        self.assertEqual(decode(received, 1).ids, tuple(ids))

    def test_fragmented_and_adjacent(self):
        parts = iter([b"\x02", b"\0\0", b"\0R", b"1\x01\0\0\0Q"])
        self.assertEqual(recv_frame(self.reader, self.deadline, lambda: self.sender.sendall(next(parts, b""))), b"R1")
        self.assertEqual(recv_frame(self.reader, self.deadline), b"Q")

    def test_short_or_oversize(self):
        for n in (0, MAX_BODY + 1):
            self.sender.sendall(LENGTH.pack(n))
            with self.assertRaises(ValueError):
                recv_frame(self.reader, self.deadline)
        self.sender.sendall(LENGTH.pack(3) + b"R")
        self.sender.close()
        with self.assertRaises(EOFError):
            recv_frame(self.reader, self.deadline)

    @unittest.skipUnless(resource.getrlimit(resource.RLIMIT_NOFILE)[0] > 1024, "low process descriptor limit")
    def test_high_fd(self):
        with socket.socket(fileno=fcntl.fcntl(self.sender, fcntl.F_DUPFD_CLOEXEC, 1024)) as high:
            send_frame(high, b"G", self.deadline)
            self.assertEqual(recv_frame(self.reader, self.deadline), b"G")
            send_frame(self.reader, b"C", self.deadline)
            self.assertEqual(recv_frame(high, self.deadline), b"C")

    def test_stalled(self):
        with self.assertRaises(TimeoutError):
            recv_frame(self.reader, time.monotonic() + .01)

    def test_domains(self):
        settings = dict(seed=2**32-2, temperature=.01, top_p=.001, top_k=64, depth=4)
        wire = encode(ChatRequest([0], 262143, settings, True))
        self.assertEqual(decode(wire, 262143).limit, 262143)
        for ceiling in (16384, 262144):
            with self.assertRaises(ValueError):
                decode(wire, ceiling)
        for bad in (wire[:8], wire[:-1], wire + b"\0", wire[:-4] + LENGTH.pack(202048)):
            with self.assertRaises(ValueError):
                decode(bad, 262143)
        for slot, value in enumerate((b"G", 2, 262144, -1, float("nan"), float("inf"), 8, 65)):
            fields = list(HEADER.unpack_from(wire))
            fields[slot] = value
            with self.assertRaises(ValueError):
                decode(HEADER.pack(*fields) + wire[HEADER.size:], 262143)

    def test_sampled_depth(self):
        for n in (3, 4, 5, 6, 7, 8):
            wire = encode(ChatRequest([1], 10, dict(seed=42, depth=n), True))
            if 4 <= n <= 7:
                self.assertEqual(decode(wire, 10).depth, n)
            else:
                with self.assertRaises(ValueError):
                    decode(wire, 10)
        # Logprobs requests encode n_logprobs in upper 16 bits of depth and require depth == 0.
        lp_wire = encode(ChatRequest([1, 2], 10, dict(depth=0, n_logprobs=6), True))
        prompt = decode(lp_wire, 10)
        self.assertEqual((prompt.depth, prompt.n_logprobs), (0, 6))
        with self.assertRaises(ValueError):
            encode(ChatRequest([1], 10, dict(depth=4, n_logprobs=2), True))

    def test_top_k(self):
        def frame(k, seed=0, depth=4):
            return encode(ChatRequest([1], 1, dict(seed=seed, depth=depth, top_k=k), True))

        for k in range(1, 65):
            self.assertEqual(decode(frame(k), 1).depth, 4)
        for k in (0, 65, 2**32 - 1):
            with self.assertRaises(ValueError):
                decode(frame(k), 1)
        with self.assertRaises(ValueError):
            decode(frame(1, -1, 7), 1)


@unittest.skipUnless(os.environ.get("ENGINE_TEST_GLIMMER_LONG"), "requires native test-glimmer-long")
class NativeTest(unittest.TestCase):
    def test_roundtrip(self):
        for ids, limit, row in (([202047] * 262143, 1, dict(depth=7)),
                                ([1], 2, dict(seed=0, depth=4, top_k=21)),
                                ([0], 262143, dict(seed=2**32-2, temperature=.01, top_p=.001, depth=4, top_k=64))):
            wire = encode(ChatRequest(ids, limit, row, True))
            parent, child = socket.socketpair()
            with parent, child, subprocess.Popen(
                [os.environ["ENGINE_TEST_GLIMMER_LONG"], "--frame"], stdin=child
            ) as proc:
                child.close()
                deadline = time.monotonic() + 10
                send_frame(parent, wire, deadline)
                self.assertEqual(recv_frame(parent, deadline), wire)
                self.assertEqual(proc.wait(timeout=5), 0)

    def test_production(self):
        self.worker(False)

    def test_suffix(self):
        self.worker(True)

    def test_conversation_switch(self):
        self.worker(False, slots=2)

    def test_sampled_widths(self):
        for depth in (4, 5, 6, 7):
            with self.subTest(depth=depth):
                self.worker(False, depth=depth)

    def worker(self, suffix, slots=1, depth=None):
        from concurrent.futures import CancelledError, ThreadPoolExecutor
        import json
        import select
        from threading import Event
        from src.models.glimmer.client import Production
        from src.models.glimmer.frames import Progress, Prompt
        from src.supervisor import _receive_op as operation

        client = Production([], {"layout.txt": "", "draft.txt": ""}, cache_generated=suffix)
        ctrl, client.control = socket.socketpair()
        native, child = socket.socketpair()
        checkpoint_step = 4096 if slots > 1 else 0
        warmed = Event()

        def serve():
            previous = None
            inactive = ()
            floor = 0
            while True:
                cmd, reply = operation(ctrl)
                if cmd == b"Q":
                    send_frame(native, b"Q", time.monotonic() + 1)
                    with reply:
                        send_frame(reply, b"Q", time.monotonic() + 1)
                    return
                wire = recv_frame(reply, time.monotonic() + 5)
                prompt = decode(wire, 16384)
                generated = [] if suffix else None
                with reply:
                    state = Progress(prompt, previous, checkpoint_step, slots, inactive, floor)
                    deadline = time.monotonic() + 5
                    send_frame(native, wire, deadline)
                    header = recv_frame(native, deadline, maximum=5)
                    self.assertEqual(header, b"K" + LENGTH.pack(state.cached))
                    send_frame(reply, header, deadline)
                    end = b"F"
                    while not state.done:
                        if select.select([reply], [], [], 0)[0]:
                            self.assertEqual(recv_frame(reply, deadline, maximum=1), b"C")
                            end = b"C"
                            send_frame(native, end, deadline)
                            break
                        send_frame(native, b"G", deadline)
                        block = recv_frame(native, deadline, maximum=2048)
                        ids = state.accept(block)
                        if generated is not None:
                            generated.extend(ids)
                        send_frame(reply, block, deadline)
                    self.assertEqual(recv_frame(native, deadline, maximum=1), end)
                    if state.prompt_ns:
                        inactive = state.inactive
                    floor = state.floor if state.draws else 0
                    stats = state.metrics()
                    stats.update(worker_pid=42, gpu_temp_c=50.0, free_vram_mib=12345)
                    send_frame(reply, b"M" + json.dumps(stats).encode(), deadline)
                    send_frame(reply, end, deadline)
                    if generated is not None:
                        decision = end if end == b"C" else recv_frame(reply, deadline, maximum=1)
                        self.assertIn(decision, (b"W", b"C"))
                        if decision == b"C":
                            generated.clear()
                    previous = prompt if state.draws else None
                if generated and previous is not None:
                    n = previous.prompt_tokens
                    used = 0
                    for tile_end in range((n + 127) // 128 * 128, n + len(generated), 128):
                        if select.select([ctrl], [], [], 0)[0]:
                            break
                        command = b"A" + LENGTH.pack(tile_end)
                        send_frame(native, command, time.monotonic() + 5)
                        self.assertEqual(recv_frame(native, time.monotonic() + 5, maximum=5), command)
                        used = tile_end + 1 - n
                    if used:
                        previous = Prompt(previous.ids + tuple(generated[:used]), previous.limit, previous.depth)
                    warmed.set()

        env = dict(os.environ, ENGINE_GLIMMER_CACHE_SLOTS=str(slots),
                   ENGINE_GLIMMER_CHECKPOINT_STEP=str(checkpoint_step))
        if suffix:
            env["ENGINE_GLIMMER_CACHE_GENERATED"] = "1"
        with subprocess.Popen([os.environ["ENGINE_TEST_GLIMMER_LONG"], "--production"], stdin=child, env=env) as proc, \
                ThreadPoolExecutor(1) as pool, ctrl, client.control, native, child:
            child.close()
            client.child = proc
            future = pool.submit(serve)
            if slots > 1:
                cases = [(8704, 1, 0, False), (4352, 1, 0, False), (8704, 1, 8576, False),
                         (4352, 1, 4224, False), (8704, 1, 8576, False)]
            elif suffix:
                cases = [(256, 257, 0, False), (526, 1, 512, False)]
            else:
                cases = [(256, 32, 0, False), (256, 2048, 128, False), (256, 32, 128, False),
                         (256, 2048, 128, True), (256, 1, 128, False)]
            for count, limit, cached, cancel in cases:
                event = Event()
                row = dict(seed=42, depth=depth) if depth else dict(depth=7)
                request = ChatRequest([2 if count == 4352 else 1] * count, limit, row, True)
                if cancel:
                    iterator = client.tokens(request, event)
                    self.assertEqual(next(iterator), 1)
                    event.set()
                    with self.assertRaises(CancelledError):
                        list(iterator)
                else:
                    self.assertEqual(list(client.tokens(request, event)), [1] * limit)
                self.assertEqual(client.metrics["cached_tokens"], cached)
                if suffix and count == 256:
                    self.assertTrue(warmed.wait(5))
            with client._channel(b"Q") as channel:
                self.assertEqual(recv_frame(channel, time.monotonic() + 5), b"Q")
            future.result(5)
            self.assertEqual(proc.wait(timeout=5), 0)


class ProgressTest(unittest.TestCase):
    def test_ring_restore_after_long_budget(self):
        from src.models.glimmer.frames import Progress, Prompt
        ids = (1,) * 10242
        old = Prompt(ids, 4096, 7)
        for new, keep in ((ids, 10240), (ids[:10240], 0), (ids[:-1], 10240),
                          (ids[:10240] + (2,), 10240), (ids[:10239] + (2, 2), 0)):
            self.assertEqual(Progress(Prompt(new, 1, 4), old).cached, keep)

    def test_periodic_rewind(self):
        from src.models.glimmer.frames import Progress, Prompt
        ids = (1,) * 10374
        old = Prompt(ids, 4096, 7)
        for step, changed, expected in [(4096, 1000, 0), (4096, 4095, 0), (4096, 4096, 4096),
                                        (4096, 5000, 4096), (8192, 5000, 0), (8192, 8192, 8192),
                                        (4096, 10368, 10368), (0, 9000, 0)]:
            new = Prompt(ids[:changed] + (2,) + ids[changed+1:], 32, 4)
            self.assertEqual(Progress(new, old, step).cached, expected)
        self.assertEqual(Progress(Prompt(ids[:8192], 1, 7), old, 4096).cached, 4096)
        self.assertEqual(Progress(Prompt(ids[:8193], 1, 7), old, 4096).cached, 8192)
        with self.assertRaises(ValueError):
            Progress(old, old, 1024)

    def test_block_validation_before_delivery(self):
        from src.models.glimmer.frames import BLOCK, Progress, Prompt
        p = Prompt((1,) * 129, 20, 7)
        state = Progress(p, None)
        for body in (b"", BLOCK.pack(b"D", 8, 1), BLOCK.pack(b"P", 128, 0),
                     BLOCK.pack(b"P", 16, 1), BLOCK.pack(b"P", 128, 1) + LENGTH.pack(1)):
            with self.assertRaises(ValueError):
                state.accept(body)
        state.accept(BLOCK.pack(b"P", 128, 10))
        state.accept(BLOCK.pack(b"P", 1, 10) + LENGTH.pack(1))
        for body in (BLOCK.pack(b"D", 7, 10) + LENGTH.pack(1), BLOCK.pack(b"D", 8, 1),
                     BLOCK.pack(b"D", 8, 1) + LENGTH.pack(202048),
                     BLOCK.pack(b"D", 8, 1) + LENGTH.pack(200008) + LENGTH.pack(1)):
            with self.assertRaises(ValueError):
                state.accept(body)
        state.accept(BLOCK.pack(b"D", 8, 10) + LENGTH.pack(200001))
        self.assertTrue(state.done)
        with self.assertRaises(ValueError):
            state.accept(BLOCK.pack(b"D", 8, 10) + LENGTH.pack(1))


class ConversationTest(unittest.TestCase):
    def test_swap_longest_hit_lru_and_periodic_floor(self):
        from src.models.glimmer.frames import Progress, Prompt

        a = Prompt((1,) * 8193, 1, 7)
        b = Prompt((2,) * 6145, 1, 7)
        c = Prompt((3,) * 129, 1, 7)
        state = Progress(c, b, 4096, 3, (a.ids[:-1],))
        self.assertEqual(state.inactive, (b.ids[:-1], a.ids[:-1]))
        self.assertEqual(state.spill_mib, 211)
        hit = Progress(a, c, 4096, 3, state.inactive)
        self.assertEqual((hit.cached, hit.floor), (8192, 8192))
        self.assertEqual(hit.inactive, (c.ids[:-1], b.ids[:-1]))
        edit = Prompt(a.ids[:5000] + (3,) * 3193, 1, 7)
        miss = Progress(edit, a, 4096, 3, hit.inactive, hit.floor)
        self.assertEqual((miss.cached, miss.floor), (0, 0))
        self.assertEqual(miss.inactive, (a.ids[:-1], c.ids[:-1]))
        for order in ((a.ids[:128], a.ids[:-1]), (a.ids[:-1], a.ids[:128])):
            state = Progress(a, None, 0, 3, order)
            self.assertEqual(state.cached, 8192)
            self.assertEqual(state.inactive, (a.ids[:128],))
        self.assertEqual(Progress(a, None, 0, 2, (a.ids,)).cached, 0)
