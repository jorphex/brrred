"""CPU-only checks of the Glimmer resident wire and native release boundaries."""

import unittest
from unittest.mock import Mock

from src.models.glimmer.cli import request
from src.models.glimmer.exchange import Exchange


def wire(size, limit=1, *, paired=False):
    row, n = request(dict(ids=[201999] * size, limit=limit), None, chat=True, prefill_chunk=32 if paired else None)
    return (b"chat32-v1 " if paired else b"") + f"1 {n}\n{row}\n".encode()


def stop(size):
    return f"token 0 0 200001\nprefill 0 {size} 1\nfinish 0 1 stop\n".encode()


def wide_wire(size, limit=1):
    row, releases = request(dict(ids=[201999] * size, limit=limit, depth=4), None,
                            draft=True, chat=True, prefill_chunk=128)
    return f"chat128-v1 1 {releases}\n{row}\n".encode()


class TestExchange(unittest.TestCase):
    def test_wide_greedy_depth(self):
        trial = b"resident128-cache-v1\n"
        w = b"chat128-v1 1 3\n1 17 -1 1 0.95 7 20 1\n"
        def draws(a, b):
            return b"".join(f"token 0 {i} 1\n".encode() for i in range(a, b))

        first = draws(0, 1) + b"prefill 0 1 1\n" + draws(1, 7) + b"step 0 1 7 6 1\n" + draws(7, 8) + b"step 0 7 1 1 1\n"
        for bad in (w.replace(b"-1", b"42"), w.replace(b"7 20", b"8 20")):
            with self.assertRaises(ValueError):
                Exchange(bad, trial, True, 0)
        with self.assertRaises(ValueError):
            Exchange(w, trial, True, 0).accept(first.replace(b"7 6 1", b"5 6 1"))
        x = Exchange(w, trial, True, 0)
        self.assertFalse(x.accept(first))
        second = draws(8, 9) + b"step 0 8 8 1 1\n" + draws(9, 16) + b"step 0 9 7 7 1\n"
        self.assertFalse(x.accept(second))
        self.assertTrue(x.accept(draws(16, 17) + b"step 0 16 1 1 1\nfinish 0 17 limit\n"))
        sampled = Exchange(w.replace(b"-1", b"42").replace(b"7 20", b"4 20"), trial, True, 1, x)
        self.assertTrue(sampled.accept(stop(1)))
        self.assertTrue(Exchange(w, trial, True, 2, sampled).accept(stop(1)))

    def test_wire(self):
        valid = b"1 2\n1 9 4294967294 1.0 1 4 64 202047\n"
        trial = b"resident\n"
        e = Exchange(valid, trial, True, 0)
        self.assertEqual((e.gates, e.cached, e.prefix, e.idle), (2, None, b"", b"Glimmer idle 0\n"))
        for bad in (valid[:-1], valid + b"\n", valid * 2, b"chat32-v1 " + valid,
                    valid.replace(b"1 2", b"1 1"), valid.replace(b"1 9", b"2 9"), valid.replace(b"1 9", b"1 129"),
                    valid.replace(b"4294967294", b"4294967295"), valid.replace(b"4294967294", b"-1"),
                    valid.replace(b"1.0", b"NaN"), valid.replace(b"1.0", b"1_0"), valid.replace(b"1.0", b"0"),
                    valid.replace(b"1 4 64", b"0.0001 4 64"), valid.replace(b"4 64", b"0 64"), valid.replace(b"64", b"1"),
                    valid.replace(b"202047", b"202048"), valid.replace(b"202047", b"-1")):
            with self.subTest(request=bad[:64]), self.assertRaises(ValueError):
                Exchange(bad, trial, True, 0)
        self.assertEqual(Exchange(wire(8191), trial, False, 0).gates, 512)
        self.assertEqual(Exchange(wire(16383), trial, False, 0).gates, 1024)
        longest = wire(32767)
        self.assertEqual(Exchange(longest, trial, False, 0).gates, 2048)
        with self.assertRaises(ValueError):
            Exchange(longest.replace(b"32767 1", b"32767 2"), trial, False, 0)
        with self.assertRaisesRegex(ValueError, "invalid Glimmer request"):
            Exchange(longest.ljust(262144), trial, False, 0)
        with self.assertRaisesRegex(ValueError, "oversized Glimmer request"):
            Exchange(longest.ljust(262145), trial, False, 0)
        for bad in (b"resident32-v1\n", b"resident", b"chat\n"):
            with self.assertRaises(ValueError):
                Exchange(valid, bad, True, 0)
        with self.assertRaises(ValueError):
            Exchange(valid, trial, False, 0)

    def test_wide_wire(self):
        trial = b"resident128-cache-v1\n"
        data = wide_wire(255)
        for bad in (data.replace(b"chat128", b"chat32"), data.replace(b"1 5\n", b"1 4\n"),
                    data.replace(b"4 20 ", b"0 20 ")):
            with self.assertRaises(ValueError):
                Exchange(bad, trial, True, 0)
        for profile, draft in ((trial, False), (b"resident128-v1\n", True), (b"resident32-cache-v1\n", True)):
            with self.assertRaises(ValueError):
                Exchange(data, profile, draft, 0)
        with self.assertRaisesRegex(ValueError, "oversized Glimmer request"):
            Exchange(data.ljust(2097153), trial, True, 0)
        longest = wide_wire(262143)
        e = Exchange(longest, trial, True, 0)
        self.assertEqual((e.chunk, e.paired, e.prefill), (128, False, 2051))
        with self.assertRaisesRegex(ValueError, "oversized prompt"):
            Exchange(longest.replace(b"262143 1", b"262143 2"), trial, True, 0)
        self.assertEqual(Exchange(wide_wire(262016, 128), trial, True, 0).gates, 2062)

    def test_resident_sweep(self):
        trial = b"resident128-cache-v1\n"
        prev = Exchange(wide_wire(1), trial, True, 0)
        self.assertTrue(prev.accept(stop(1)))
        sweep = Mock()
        Exchange(wide_wire(2), trial, True, 1, prev, checkpoint=sweep)
        sweep.assert_not_called()
        data = wide_wire(262143)
        current = Exchange(data, trial, True, 1, prev, checkpoint=sweep)
        sweep.assert_called_once_with()
        self.assertEqual(current.prompt_tokens, 262143)
        with self.assertRaisesRegex(ValueError, "invalid Glimmer request"):
            Exchange(data + b" ", trial, True, 1, prev, checkpoint=sweep)
        sweep.side_effect = RuntimeError("thermal sample gap")
        with self.assertRaisesRegex(RuntimeError, "thermal sample gap"):
            Exchange(data, trial, True, 1, prev, checkpoint=sweep)

    def test_wide_cache(self):
        trial = b"resident128-cache-v1\n"
        for size, tiles, extended in ((2143, 19, 2112), (2175, 20, 2048), (2176, 17, 2048), (2177, 18, 2176)):
            with self.subTest(size=size):
                data = wide_wire(size, 9)
                cold = Exchange(data, trial, True, 0)
                self.assertEqual((cold.cached, cold.gates), (0, tiles + 1))
                for _ in range(tiles - 1):
                    self.assertFalse(cold.accept(b""))
                self.assertTrue(cold.accept(stop(size)))
                warm = Exchange(data, trial, True, 1, cold)
                self.assertEqual((warm.prefill, warm.gates), (1, 2))
                self.assertTrue(warm.accept(stop(size)))
                follow = Exchange(wide_wire(size + 1), trial, True, 2, warm)
                self.assertEqual(follow.cached, extended)
                self.assertEqual(Exchange(wide_wire(size - 1), trial, True, 2, warm).cached, 0)
                # Editing 129 tokens back after wrap would expose overwritten rows.
                header, row = data.splitlines()
                fields = row.split()
                fields[7 + 2048] = b"1"
                changed = header + b"\n" + b" ".join(fields) + b"\n"
                self.assertEqual(Exchange(changed, trial, True, 2, warm).cached, 0 if size == 2177 else 2048)

    def test_mirror_prime(self):
        self.check_prime(b"resident32-cache-mirror-v1\n", 1)

    def test_wide_mirror_prime(self):
        self.check_prime(b"resident32-cache-mirror-v1\n", 1, chunk=128)

    def test_mirror_width_lock(self):
        trial = b"resident32-cache-mirror-v1\n"
        wide = wide_wire(1)
        narrow = wide.replace(b"chat128", b"chat32")
        for first, other in ((wide, narrow), (narrow, wide)):
            previous = Exchange(first, trial, True, 0)
            self.assertTrue(previous.accept(stop(1)))
            with self.assertRaisesRegex(ValueError, "sequence"):
                Exchange(other, trial, True, 1, previous)
        with self.assertRaises(ValueError):
            Exchange(wide, b"resident32-cache-three-v1\n", True, 0)
        with self.assertRaises(ValueError):
            Exchange(wide, trial, False, 0)

    def test_three_prime(self):
        self.check_prime(b"resident32-cache-three-v1\n", 2)

    def check_prime(self, trial, primes, chunk=32):
        with self.assertRaisesRegex(ValueError, "profile"):
            Exchange(wire(2048, paired=True), trial, False, 0)
        cases = ((2047, 65, 0), (2048, 64, primes), (8128, 254, primes), (16320, 510, primes), (32704, 1022, primes))
        if chunk == 128:
            cases = ((2047, 19, 0), (2048, 16, primes), (262016, 2047, primes))
        for size, tiles, prime in cases:
            row, releases = request(dict(ids=[1] * size, limit=64, depth=4), None,
                                    draft=True, chat=True, prefill_chunk=chunk)
            data = f"chat{chunk}-v1 1 {releases}\n{row}\n".encode()
            base = Exchange(data, f"resident{chunk}-cache-v1\n".encode(), True, 0)
            self.assertEqual(base.gates, tiles + 7)
            cold = Exchange(data, trial, True, 0)
            self.assertEqual((cold.chunk, cold.paired), (chunk, chunk == 32))
            self.assertEqual((cold.cached, cold.gates), (0, base.gates + prime))
            for _ in range(tiles + prime - 1):
                self.assertFalse(cold.accept(b""))
            self.assertTrue(cold.accept(stop(size)))
            warm = Exchange(data, trial, True, 1, cold)
            self.assertGreater(warm.cached, 0)
            self.assertEqual(warm.gates, 8)
            self.assertTrue(warm.accept(stop(size)))
            changed = Exchange(data.replace(b"20 1 ", b"20 2 ", 1), trial, True, 2, warm)
            self.assertEqual((changed.cached, changed.gates), (0, cold.gates))

    def test_cache(self):
        for paired, trial in [(False, b"resident-cache-v1\n"), (True, b"resident32-cache-v1\n")]:
            first = Exchange(wire(157, paired=paired), trial, False, 0)
            self.assertEqual(first.prefix, b"Glimmer cached 0 0\n")
            with self.assertRaises(ValueError):
                Exchange(wire(157, paired=paired), trial, False, 1, first)
            for i in range(5 if paired else 9):
                self.assertFalse(first.accept(b""))
            self.assertTrue(first.accept(stop(157)))
            second = Exchange(wire(157, paired=paired), trial, False, 1, first)
            self.assertEqual(second.prefix, b"Glimmer cached 1 144\n")
            self.assertEqual(second.gates, 1)
            self.assertTrue(second.accept(stop(157)))
            third = Exchange(wire(160, paired=paired), trial, False, 2, second)
            self.assertEqual(third.cached, 128 if paired else 144)
            self.assertTrue(third.accept(stop(160)))

    def test_cache_ring(self):
        for paired, trial in [(False, b"resident-cache-v1\n"), (True, b"resident32-cache-v1\n")]:
            first = Exchange(wire(8064, 128, paired=paired), trial, False, 0)
            for _ in range(first.prefill - 1):
                self.assertFalse(first.accept(b""))
            self.assertTrue(first.accept(stop(8064)))
            data = wire(8128, 64, paired=paired)
            follow = Exchange(data, trial, False, 1, first)
            self.assertEqual(follow.cached, 8032 if paired else 8048)
            self.assertEqual(follow.prefill, 3 if paired else 5)
            fields = data.splitlines()[1].split()
            fields[7 + 8031] = b"1"
            edited = data.splitlines()[0] + b"\n" + b" ".join(fields) + b"\n"
            self.assertEqual(Exchange(edited, trial, False, 1, first).cached, 0)
            for _ in range(follow.prefill - 1):
                self.assertFalse(follow.accept(b""))
            self.assertTrue(follow.accept(stop(8128)))
            self.assertEqual(Exchange(wire(8112, paired=paired), trial, False, 2, follow).cached, 0)

    def test_target(self):
        e = Exchange(wire(49, 2, paired=True), b"resident32-v1\n", False, 0)
        self.assertEqual(e.gates, 3)
        with self.assertRaises(ValueError):
            e.accept(stop(49))
        for i in range(2):
            self.assertFalse(e.accept(b""))
        self.assertTrue(e.accept(b"token 0 0 200007\nprefill 0 49 1\ntoken 0 1 0\nstep 0 49 1 1 1\nfinish 0 2 limit\n"))
        with self.assertRaises(ValueError):
            e.accept(b"")

    def test_draft_groups(self):
        e = Exchange(b"1 3\n1 17 1 0.01 0.001 4 20 0\n", b"resident\n", True, 0)
        first = (b"token 0 0 1\nprefill 0 1 0\ntoken 0 1 1\ntoken 0 2 2\nstep 0 1 5 2 4\n"
                 b"token 0 3 3\ntoken 0 4 4\ntoken 0 5 5\ntoken 0 6 6\ntoken 0 7 7\nstep 0 3 5 5 8\n")
        last = b"token 0 8 200008\nstep 0 8 5 1 9\nfinish 0 9 stop\n"
        for bad in (b"", first[:-1], first + last, first.replace(b"0 1 1", b"0 1 202048"),
                    first.replace(b"0 1 1", b"0 1 200001"), first.replace(b"prefill 0 1", b"prefill 0 2"),
                    first.replace(b"5 2 4", b"5 1 4"), first.replace(b"3 5 5", b"3 6 5")):
            with self.assertRaises(ValueError):
                e.accept(bad)
            self.assertEqual(e.index, 0)
        self.assertFalse(e.accept(first))
        for bad in (first, last[:-1], last.replace(b"8 200008", b"9 200008"), last.replace(b"stop", b"limit"),
                    last + e.idle, last.replace(b"step 0 8", b"step 0 9"), last.replace(b"9 stop", b"8 stop")):
            with self.assertRaises(ValueError):
                e.accept(bad)
        self.assertTrue(e.accept(last))
        self.assertEqual(e.index, 2)
