from itertools import permutations
import unittest
from unittest.mock import patch

from benchmarks.deepseek_ceiling import compare, online
from src.models.deepseek.adaptive import Demand, admit
from src.models.deepseek.optimal import optimal, priorities, successors
from src.models.deepseek.placement import Layer, Link, _step, _totals
from src.models.deepseek.residency import Costs


class OptimalTests(unittest.TestCase):
    rows = ((1, 2, 3, 4, 5, 6), (0, 2, 3, 4, 5, 7), (0, 1, 2, 4, 6, 7))
    link = Link(128, 2)

    def layer(self, resident):
        return Layer(0, [list(resident), [4, 5], [6, 7]])

    def test_exhaustive_orderings_and_replay(self):
        for slots in ((), (0,), (0, 1), (0, 1, 2, 3)):
            for costs in (Costs(2, 4, 1), Costs(1, 3, 5)):
                # Enumerate all rankings of the four non-peer experts directly.
                states = {slots: (0, 0)}
                for picks in self.rows:
                    following = {}
                    for cache, score in states.items():
                        choices = set()
                        local = set(picks)-{4, 5, 6, 7}
                        for n in range(1+(len(local-set(cache)) if cache else 0)):
                            for order in permutations(range(4)):
                                layer = self.layer(cache)
                                stats = _totals()
                                rank = {e: order.index(e) for e in order}
                                _step(layer, picks, "pcie", costs, self.link, 100, stats, rank, stage=n)
                                self.assertEqual(stats["fill_bytes"], n*100)
                                after = tuple(sorted(layer.cache))
                                choices.add((n, after))
                                pair = score[0]+stats["ticks"], score[1]+n
                                if after not in following or pair < following[after]:
                                    following[after] = pair
                        self.assertEqual(choices, {
                            (n, tuple(sorted(s))) for n in range(1+(len(local-set(cache)) if cache else 0))
                            for s in successors(frozenset(cache), local, n)})
                    states = following
                layer = self.layer(slots)
                ticks, loads, path = optimal(layer, self.rows, costs, self.link, 100)
                self.assertEqual((ticks, loads), min(states.values()))
                self.assertEqual(tuple(layer.cache), slots)
                stats = _totals()
                for picks, (n, keep) in zip(self.rows, path, strict=True):
                    _step(layer, picks, "pcie", costs, self.link, 100, stats, priorities(keep), stage=n)
                    self.assertEqual(set(layer.cache), keep)
                self.assertEqual((stats["ticks"], stats["fill_bytes"]), (ticks, loads*100))

    def test_causal_decision_and_no_speculative_mutation(self):
        costs = Costs(1, 4, 3)
        warm = self.layer([0, 1])
        demand = Demand(8)
        demand.observe(self.rows[0])
        rank = demand.rank(True)
        n = admit(warm, self.rows[0], rank, costs, self.link, 100)
        self.assertEqual(list(warm.cache), [0, 1])
        self.assertEqual(warm.peers, {4: 1, 5: 1, 6: 2, 7: 2})
        expected = _totals()
        _step(self.layer([0, 1]), self.rows[0], "pcie", costs, self.link, 100, expected, rank, stage=n)
        for suffix in self.rows[1:]:
            def stream():
                yield self.rows[0]
                # The first decision must precede access to the next row.
                self.assertEqual(decisions, [(rank, n)])
                yield suffix

            def record(layer, picks, priority, *args):
                chosen = admit(layer, picks, priority, *args)
                decisions.append((priority, chosen))
                return chosen

            decisions = []
            with patch("benchmarks.deepseek_ceiling.admit", record):
                online(warm, [], stream(), costs, self.link, 100, 8)
        self.assertEqual(online(warm, [], self.rows[:1], costs, self.link, 100, 8)["adaptive"], expected)
        self.assertEqual(list(warm.cache), [0, 1])

    def test_profile_cannot_consume_decode(self):
        with self.assertRaisesRegex(ValueError, "profiling"):
            list(compare(7, [self.rows*3]*5, 100, (8, 8, 4), self.link))

    def test_no_decode_and_fixed_capacity(self):
        for n in (9, 12):
            rows = [self.rows[i%3] for i in range(n)]
            results = list(compare(9, [rows]*5, 100, (16, 16, 8), self.link))
            self.assertEqual(len(results), 5)
            for row in results:
                self.assertEqual(row["decode_ticks"], 30*(n-9))
                self.assertEqual(row["decode_loads"], 0)
                self.assertEqual(row["ticks"], row["prefill_ticks"]+row["decode_ticks"])

    def test_empty_and_impossible_decisions(self):
        costs = Costs(1, 4, 1)
        self.assertEqual(optimal(self.layer([0]), [], costs, self.link, 100), (0, 0, ()))
        for slots, fills in (([], 1), ([0], 4), ([0], -1)):
            with self.assertRaises(ValueError):
                self.layer(slots).route(self.rows[0], "pcie", costs, self.link,
                                        rank=priorities(()), stage=fills)
        with self.assertRaises(ValueError):
            optimal(self.layer([9]), self.rows, costs, self.link, 100)
