import unittest

from benchmarks.deepseek_scale import (DECODE, EXPERTS, OWNERS, PROFILE, SIZES, ScaleLink,
                                       capacity, routes, simulate)
from src.models.deepseek.placement import Layer, _step, _totals
from src.models.deepseek.residency import Costs


class ScaleTests(unittest.TestCase):
    def test_header_and_card_limits(self):
        self.assertEqual((len(SIZES), EXPERTS), (40, 384))
        self.assertEqual((sum(SIZES)*384, sum(SIZES)*6), (109565706240, 1711964160))
        self.assertEqual(set(SIZES), {6912000, 7649280})
        for gib, expected in ((20, [206, 235, 238]), (26, [268, 305, 310])):
            budget = gib*2**30
            slots, used = capacity(budget)
            self.assertEqual(slots, expected)
            for card, count in enumerate(slots):
                step = sum(size for owner, size in zip(OWNERS, SIZES) if card == owner)
                self.assertEqual(used[card], count*step)
                self.assertLessEqual(used[card], budget)
                self.assertGreater(used[card]+step, budget)

    def test_paired_demand(self):
        for name in ("uniform", "concentrated", "shift"):
            history, rows = routes(name, 17)
            self.assertEqual((history, rows), routes(name, 17))
            self.assertEqual((len(history), len(rows)), (PROFILE, DECODE))
            for picks in history+rows:
                self.assertEqual(len(picks), 6)
                self.assertEqual(len(set(picks) & set(range(384))), 6)
        history, rows = routes("shift", 17)
        before, stable = routes("concentrated", 17)
        self.assertEqual((history, rows[:DECODE//2]), (before, stable[:DECODE//2]))
        self.assertNotEqual(rows[DECODE//2:], stable[DECODE//2:])

    def test_activation_bytes_and_time(self):
        totals = _totals()
        _step(Layer(0, [[], [], []]), range(6), "pcie", Costs(10, 40, 100),
              ScaleLink(32768, 2), SIZES[0], totals)
        self.assertEqual(totals["cpu_bytes"], 7*5120*4)
        self.assertEqual(totals["ticks"], 240+1+4+2)

    def test_fully_resident(self):
        results = list(simulate("uniform", 40, 32768))
        self.assertEqual({r["mode"] for r in results}, {"local", "frequency", "recent", "adaptive"})
        for row in results:
            self.assertEqual(row["resident"], DECODE*40*6)
            self.assertEqual(row["ticks"], row["resident"]*10)
            self.assertEqual(row["cpu_bytes"]+row["fill_bytes"], 0)
