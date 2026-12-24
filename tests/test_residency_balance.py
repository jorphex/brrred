from itertools import product
import unittest

from benchmarks.deepseek_balance import replay
from src.models.deepseek.balance import dispatch
from src.models.deepseek.placement import Layer, Link, _account, _totals
from src.models.deepseek.residency import Costs


class BalanceTests(unittest.TestCase):
    def test_all_hit_subsets_and_demand_identity(self):
        for hits, cpu, rate, load, shared in product(range(7), (4, 20, 40, 80), (32, 4096),
                                                     (4, 16, 80), (0, 10)):
            picks = tuple(reversed(range(6-hits, 12-hits)))
            costs = Costs(10, cpu, load)
            link = Link(rate, 2)
            base = Layer(0, [range(6), [], []])
            jobs, timing = base.route(picks, "pcie", costs, link)
            fills = timing["fills"]
            misses = 6-hits-fills
            # Enumerate identities. With no hit victim, the last device job
            # is bounded by total work and each copy plus its remaining jobs.
            scores = []
            for mask in product((0, 1), repeat=hits):
                n = misses+sum(mask)
                device = max([shared+(6-n)*10]+[k*load+(fills+1-k)*10 for k in range(1, fills+1)])
                transfer = link.activation(1, n)+2 if n else 0
                scores.append((max(device, n*cpu)+transfer, sum(mask)))
            for mode in ("local", "one", "best"):
                layer = Layer(0, [range(6), [], []])
                routed, result = dispatch(layer, picks, costs, link, mode, shared=shared)
                totals = _totals()
                _account(totals, 0, routed, result, costs, link, 100, 0)
                moved = result["moved"]
                if mode == "best":
                    self.assertEqual((totals["ticks"], moved), min(scores))
                else:
                    self.assertEqual(moved, int(mode == "one" and hits and not misses))
                    self.assertIn((totals["ticks"], moved), scores)
                self.assertEqual(layer.cache, base.cache)
                self.assertEqual([j for _, j in routed if j.lane == "staged"],
                                 [j for _, j in jobs if j.lane == "staged"])
                self.assertEqual(sorted((j.slots[0], j.expert) for _, j in routed), list(enumerate(picks)))
                self.assertEqual(totals["cpu"], misses+moved)
                self.assertEqual(totals["cpu_bytes"], (1+misses+moved)*link.row_bytes if misses+moved else 0)
                self.assertEqual(result["dma_end"], fills*load)

    def test_link_window_and_barriers(self):
        rate = 32768
        full = tuple(range(6))
        miss = tuple(range(1, 7))
        # The first layer has 60 concurrent ticks. The next layer's previous
        # miss can use all 60, never the surrounding activation or handoff.
        def run(duration=60, second=miss, first=full, mode="prefetch"):
            warm = [(Layer(0, [full, [], []]), [], [full, first], 40*rate),
                    (Layer(1, [[], full, []]), [], [miss, second], duration*rate)]
            return replay(warm, rate, 40, mode)

        plain = run(mode="best")
        serial = run(mode="serial")
        self.assertEqual(serial["handoff_bytes"], 2*4*5120*4)
        self.assertEqual(serial["ticks"], plain["ticks"]+4*10+2*(3+2))
        hit = run()
        self.assertEqual(hit["ticks"], 4*(60+4)+2*(3+2))
        self.assertEqual(hit["serialized_ticks"], hit["ticks"]+60)
        self.assertEqual(hit["prefetch_bytes"], 60*rate)
        self.assertEqual((hit["prefetches"], hit["prefetch_hits"], hit["prefetch_used"]), (1, 1, 1))
        self.assertEqual(hit["victim_hits"], 0)
        # Same history, different next picks. The same copy evicts a useful slot.
        waste = run(second=full)
        self.assertEqual(waste["prefetch_bytes"], hit["prefetch_bytes"])
        self.assertEqual((waste["prefetch_hits"], waste["victim_hits"]), (0, 1))
        self.assertEqual(run(duration=61)["prefetches"], 0)
        busy = run(first=(0, 1, 2, 3, 6, 7))
        self.assertEqual(busy["fill_bytes"], 40*rate)
        self.assertEqual(busy["prefetches"], 0)

    def test_reject_unsupported_cache_before_dispatch(self):
        for layout in ([range(5), [], []], [range(6), [6], []]):
            layer = Layer(0, layout)
            with self.assertRaises(ValueError):
                dispatch(layer, range(1, 7), Costs(10, 40, 14), Link(1024, 2), "best")
            self.assertEqual(list(layer.cache), list(layout[0]))
