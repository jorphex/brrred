from collections import Counter
from itertools import chain, product
import unittest

from benchmarks.deepseek import report
from benchmarks.deepseek_sweep import cases, paired
from src.models.deepseek.placement import (
    Layer, Link, OWNERS, THREE_POLICIES, _step, _totals, forecasts, joint_placement, placement,
    simulate_three,
)
from src.models.deepseek.residency import Costs


class WorkloadTests(unittest.TestCase):
    def test_prefix_and_early_stop(self):
        head = "prompt 1\nffn_moe_topk-0 0 1 2 3 4 5\n"
        ids = " 2"*12
        short = head+"output"+ids+"\nbytes 35\neos 0\n"
        long = head+"logits 1\noutput"+ids+" 262\nbytes 35 36\neos 1\n"
        self.assertEqual(paired(short, long), ("limit", "eos"))
        early = head+"output 262\nbytes\neos 1\n"
        self.assertEqual(paired(early, early), ("eos", "eos"))
        for bad in (long.replace("0 1 2", "1 0 2"), long.replace("output 2", "output 3"),
                    long.replace("35", "36"), long.replace("eos 1", "eos 0")):
            with self.assertRaises(ValueError):
                paired(short, bad)

    def test_controls_once_per_config_and_eos_cost(self):
        row = "".join(f"ffn_moe_topk-{i} 0 1 2 3 4 5\n" for i in range(len(OWNERS)))
        prompt = "prompt"+" 1"*9+"\n"+row*9
        for output, decode in (("output 262", 0), (row+"output 2 262", 1)):
            trace = prompt+output+"\n"
            rows = list(cases(trace, 100, (10, 10, 0), 1024))
            self.assertEqual(len(rows), 5+3*4)
            self.assertEqual(len({(r["mode"], r["method"], r["buffers"]) for r in rows}), len(rows))
            for r in rows:
                self.assertEqual(r["buffers"][-1], "0")
                self.assertEqual((r["prefill_positions"], r["decode_positions"]), (1, decode))
                self.assertGreater(r["prefill_ticks"], 0)
                self.assertEqual(r["decode_ticks"] > 0, bool(decode))
                self.assertEqual(r["ticks"], r["prefill_ticks"]+r["decode_ticks"])
            ref = report(trace, 100, None, 8, 8, Costs(1, 4, 3), budgets=(1000, 1000, 0),
                         link=Link(1024, 2), buffers=(1, 1, 0))["buffered"]
            actual = next(r for r in rows if r["buffers"] == "110" and r["method"] == "transition"
                          and r["mode"] == "buffer")
            result = ref["overlap"].get("transition", {})
            self.assertEqual(actual["weight_bytes"], ref["prefill"]["fill_bytes"]+result.get("weight_bytes", 0))
            self.assertEqual(actual["decode_ticks"], result.get("ticks", 0))


class ThreeDeviceTests(unittest.TestCase):
    counts = [Counter({0: 9, 1: 8, 2: 7, 3: 6, 4: 5, 5: 4, 6: 3, 7: 2})] + [Counter() for _ in OWNERS[1:]]
    picks = (0, 1, 2, 3, 6, 7, 1, 2, 4, 5, 6, 7)
    costs = Costs(device=2, cpu=3, load=1)

    def replay(self, budgets=(2048, 2048, 2048), link=Link(256, 2)):
        requests = (("prefill", 0, iter(self.picks)), ("decode", 0, self.picks[:6]))
        return simulate_three(self.counts, requests, 1024, budgets, self.costs, link)

    def test_equal_hot_set_and_capacity(self):
        for budgets in ((4095, 2048, 1024), (8192, 0, 0), (0, 0, 0), (16000, 16000, 16000)):
            result = self.replay(budgets)
            hot = []
            for layout in result["placements"].values():
                pairs = [(i, e) for i, layer in enumerate(layout["initial"]) for ids in layer for e in ids]
                self.assertEqual(len(pairs), len(set(pairs)))
                self.assertEqual(len(pairs), min(40, sum(b//1024 for b in budgets)))
                self.assertTrue(all(u <= b for u, b in zip(layout["used_bytes"], budgets)))
                hot.append(set(pairs))
                for phase, totals in layout["phases"].items():
                    for row in totals.values():
                        self.assertEqual(sum(row["device_picks"])+row["cpu"],
                                         12 if phase == "prefill" else 6)
            self.assertEqual(*hot)
        for budgets in ((1, 2), (0, 0, -1)):
            with self.assertRaises(ValueError):
                self.replay(budgets)
        with self.assertRaises(ValueError):
            self.replay(link=Link(0, 1))

    def test_joint_against_whole_graph_search(self):
        profile = [[self.picks[:6], self.picks[6:], tuple(range(6))] for _ in OWNERS]
        counts = [Counter(chain.from_iterable(rows)) for rows in profile]
        caps = (3, 2, 1)
        link = Link(256, 2)
        costs = Costs(2, 3, 4)
        warm = placement(counts, caps, True)
        hot = [(i, e) for i, layer in enumerate(warm) for ids in layer for e in ids]

        def score(layout):
            layers = [Layer(owner, slots) for owner, slots in zip(OWNERS, layout)]
            ticks = []
            for batch in (2, 1):
                totals = _totals()
                for start in range(0, 3, batch):
                    for layer, rows in zip(layers, profile):
                        picks = tuple(chain.from_iterable(rows[start:start+batch]))
                        _step(layer, picks, policy, costs, link, 1024, totals)
                ticks.append(totals["ticks"])
            return sum(ticks), ticks[1], layout

        for policy in ("fixed", "pcie"):
            expected = []
            for devices in product(range(3), repeat=len(hot)):
                if tuple(devices.count(d) for d in range(3)) != caps:
                    continue
                layout = [[[], [], []] for _ in OWNERS]
                for (i, e), device in zip(hot, devices):
                    layout[i][device].append(e)
                expected.append(score(layout))
            initial, ticks = joint_placement(profile, 2, caps, policy, costs, link, 1024)
            self.assertEqual((sum(ticks.values()), ticks["decode"], initial), min(expected))
            for n in (0, 40):
                initial, ticks = joint_placement(profile, 2, (n, 0, 0), policy, costs, link, 1024)
                self.assertEqual(sum(len(layer[0]) for layer in initial), n)
                self.assertEqual((sum(ticks.values()), ticks["decode"], initial), score(initial))

    def test_payloads_and_barriers(self):
        result = self.replay()
        self.assertEqual(result["costs"]["load"], 4)
        layout = result["placements"]["balanced"]
        self.assertEqual(layout["initial"][0], [[5, 0], [4, 1], [3, 2]])
        fixed = layout["phases"]["prefill"]["fixed"]
        # Two rows out per destination. Return three picks per peer and four from CPU.
        self.assertEqual(fixed, dict(device_picks=[2, 3, 3], resident=2, peer=6, staged=0,
                                     cpu=4, peer_bytes=1280, cpu_bytes=768, fill_bytes=0,
                                     activation_ticks=9, parallel_ticks=12, copy_wait_ticks=0,
                                     sync_ticks=2, ticks=23))
        lru = layout["phases"]["prefill"]["lru"]
        # Owner releases at ticks 2 and 4, copies finish at 6 and 10, compute at 14.
        self.assertEqual((lru["ticks"], lru["fill_bytes"], lru["copy_wait_ticks"]), (22, 2048, 2))
        self.assertEqual(layout["phases"]["decode"]["lru"]["resident"], 2)
        self.assertEqual(layout["phases"]["decode"]["fixed"]["resident"], 1)
        self.assertEqual(layout["phases"]["prefill"]["split"]["fill_bytes"], 1024)

    def test_causal_forecasts(self):
        a, b = tuple(range(6)), tuple(range(2, 8))
        prefix = [a, b, a[::-1]]
        hits, left = forecasts(prefix+[a, a], 3)
        _, right = forecasts(prefix+[b, b], 3)
        self.assertEqual(hits["recent"], 12)
        for name, expected in (("frequency", a), ("transition", b)):
            rank = left[name][0]
            self.assertEqual(rank, right[name][0])
            self.assertEqual({e for e in rank if rank[e] < 6}, set(expected))
        self.assertNotEqual(left["frequency"][2], right["frequency"][2])
        # An unseen predecessor falls back to cumulative demand.
        _, cold = forecasts([a, a, b, a], 3)
        self.assertEqual(cold["frequency"][0], cold["transition"][0])

    def test_prediction_scores_prior_row_and_keeps_prefill_cache(self):
        def row(picks):
            return "".join(f"ffn_moe_topk-{i} {picks}\n" for i in range(len(OWNERS)))

        a, b, c = row("0 1 2 3 4 5"), row("1 2 3 4 5 6"), row("0 2 3 4 5 6")
        prompt = "prompt 1 2\n"+a+b
        def run(suffix):
            return report(prompt+suffix, 100, None, 1, 2, Costs(1, 100, 1),
                          budgets=(100, 0, 0), link=Link(128, 1), predict=True)

        self.assertEqual(run("output 3\n")["prediction"], {})
        result = run(b+c+"output 3 4 5\n")
        predicted = result["prediction"]
        # Last prefill row predicts b exactly, then b overlaps c in five picks.
        self.assertEqual(result["forecast_hits"]["recent"], 11*len(OWNERS))
        for name in ("frequency", "transition"):
            self.assertEqual(result["forecast_hits"][name], 10*len(OWNERS))
        # All start with expert 6. After b the baseline keeps 5, ranked
        # staging keeps 1, which c does not request.
        baseline = result["placements"]["local"]["phases"]["decode"]["pcie"]
        self.assertEqual((baseline["resident"], baseline["fill_bytes"]), (2, 1000))
        for stats in predicted.values():
            self.assertEqual((stats["resident"], stats["fill_bytes"]), (1, 1100))
        with self.assertRaisesRegex(ValueError, "three budgets"):
            report(prompt+"output 3\n", 100, 1, 1, 2, self.costs, predict=True)

    def test_ranked_decode_retains_hot_experts(self):
        picks = tuple(range(6))
        rank = dict(enumerate(range(8)))
        costs, link = Costs(1, 100, 1), Link(1024, 2)
        for slots, expected in (([0, 1, 2, 3], {0, 1, 2, 4}), ([6, 7], {0, 1}), ([], set())):
            layer = Layer(0, [slots, [5], []])
            routed, _ = layer.route(picks, "pcie", costs, link, rank=rank)
            self.assertEqual(set(layer.cache), expected)
            self.assertEqual(layer.peers, {5: 1})
            self.assertEqual(sorted((s, job.expert) for _, job in routed for s in job.slots),
                             list(enumerate(picks)))
        with self.assertRaisesRegex(ValueError, "one decode row"):
            layer.route(self.picks, "pcie", costs, link, rank=rank)

    def test_rank_only_breaks_equal_cost_choices(self):
        picks = (2, 4, 5, 7, 0, 1)
        rank = {e: 7-e for e in range(8)}
        for mask in range(128):
            slots = [[e for e in range(7) if mask >> e & 1], [], [7]]
            for costs in (Costs(1, 4, 3), Costs(2, 30, 1)):
                args = (picks, "pcie", costs, Link(128, 2))
                _, before = Layer(0, slots).route(*args)
                layer = Layer(0, slots)
                routed, after = layer.route(*args, rank=rank)
                self.assertEqual(before, after)
                self.assertEqual(len(layer.cache), len(slots[0]))
                self.assertEqual(sorted((s, job.expert) for _, job in routed for s in job.slots),
                                 list(enumerate(picks)))

    def test_copy_window_uses_selected_schedule(self):
        picks = tuple(range(6))
        costs = Costs(1, 4, 3)
        # One copy wins at 7 ticks including the CPU round trip. Its victim
        # releases at 1 and the copy ends at 4. Two copies would end at 7.
        layer = Layer(0, [[0, 1, 2, 3], [], []])
        totals = _totals()
        free = _step(layer, picks, "pcie", costs, Link(1024, 0), 1024, totals)
        self.assertEqual((totals["ticks"], totals["fill_bytes"], free), (7, 1024, 1))
        # No copies. Only the peer compute is available, excluding both
        # directions of activation traffic and the barrier.
        layer = Layer(0, [[], picks, []])
        totals = _totals()
        free = _step(layer, picks, "pcie", costs, Link(128, 9), 128, totals)
        self.assertEqual((totals["ticks"], free), (22, 6))

    def test_prefetch_uses_one_existing_slot(self):
        rank = dict(enumerate(range(8)))
        costs = Costs(1, 4, 3)
        layer = Layer(0, [[7, 0], [1], [2]])
        self.assertIsNone(layer.prefetch(rank, 2, costs))
        self.assertEqual(list(layer.cache), [7, 0])
        self.assertEqual(layer.prefetch(rank, 3, costs), (3, 7))
        self.assertEqual(list(layer.cache), [0, 3])
        self.assertEqual(layer.peers, {1: 1, 2: 2})
        self.assertIsNone(layer.prefetch(rank, 30, costs))
        # A bad forecast evicts 7. The actual router still gets every term.
        picks = (7, 0, 1, 2, 4, 5)
        jobs, _ = layer.route(picks, "pcie", costs, Link(1024, 2))
        self.assertEqual(sorted((s, job.expert) for _, job in jobs for s in job.slots),
                         list(enumerate(picks)))
        self.assertEqual(len(layer.cache), 2)
        for slots in ([[], [], []], [[7], list(range(6)), []], [[0], [], []]):
            self.assertIsNone(Layer(0, slots).prefetch(rank, 30, costs))

    def test_buffer_hit_does_not_become_a_cache_slot(self):
        layer = Layer(0, [[2], [0, 1, 4], []])
        rank = dict(enumerate(range(8)))
        buffered = layer.candidate(rank)
        self.assertEqual(buffered, 3)
        self.assertEqual(list(layer.cache), [2])
        picks = tuple(range(6))
        routed, timing = layer.route(picks, "pcie", Costs(2, 30, 3), Link(1024, 2),
                                     rank=rank, buffered=buffered)
        # Buffer finishes at 2, resident at 4. Demand load finishes at 7.
        self.assertEqual((timing["dma_end"], timing["ticks"], timing["fills"]), (7, 9, 1))
        self.assertEqual([job.expert for d, job in routed if d == 0], [3, 2, 5])
        self.assertEqual(list(layer.cache), [5])
        self.assertEqual(layer.peers, {0: 1, 1: 1, 4: 1})
        self.assertEqual(sorted((s, job.expert) for _, job in routed for s in job.slots),
                         list(enumerate(picks)))

    def test_one_buffer_per_card_and_release(self):
        layer = Layer(0, [[], [1, 2, 3, 4, 5], []])
        rank = dict(enumerate(range(8)))
        costs, link = Costs(2, 3, 3), Link(1024, 2)
        self.assertEqual(layer.candidate(rank), 0)
        # Five peer jobs take ten ticks. A same-card prefetch has to wait
        # for expert zero, while another card can use all ten ticks.
        for owner, available in ((0, 8), (1, 10)):
            totals = _totals()
            free = _step(layer, tuple(range(6)), "pcie", costs, link, 1024, totals, rank,
                         buffered=0, next_owner=owner)
            self.assertEqual((free, totals["resident"], totals["cpu"]), (available, 1, 0))
            self.assertFalse(layer.cache)
        # A wrong forecast releases immediately, with no carry into a later row.
        for buffered, picks in ((0, tuple(range(1, 7))), (None, tuple(range(6)))):
            totals = _totals()
            free = _step(layer, picks, "pcie", costs, link, 1024, totals, rank,
                         buffered=buffered, next_owner=0)
            self.assertEqual((free, totals["resident"], totals["cpu"]), (10, 0, 1))

    def test_overlap_only_uses_prior_forecast_and_previous_decode_layer(self):
        def row(picks):
            return "".join(f"ffn_moe_topk-{i} {picks}\n" for i in range(len(OWNERS)))

        a, b = row("2 3 4 5 6 7"), row("0 1 4 5 6 7")
        prompt = "prompt 1 2 3\n"+a+b+b
        def run(suffix, size=100):
            return report(prompt+suffix, size, None, 1, 1, Costs(1, 1, 5),
                          budgets=(2*size, 2*size, size), link=Link(1024, 0), overlap=True)

        self.assertEqual(run("output 4\n")["overlap"], {})
        # Expert 2 starts resident in each layer. No demand load beats CPU.
        # The forecast prefers 4. Only layer zero lacks a prior window.
        good = run(b+"output 4 5\n")
        bad = run(row("0 1 2 5 6 7")+"output 4 5\n")
        for method in ("frequency", "transition"):
            before = good["prediction"][method]
            after = good["overlap"][method]
            self.assertEqual((before["ticks"], after["ticks"]), (40, 36))
            self.assertEqual((after["windows"], after["prefetches"], after["prefetch_hits"]), (4, 4, 4))
            self.assertEqual((after["victim_hits"], after["fill_bytes"], after["weight_bytes"]), (0, 0, 400))
            self.assertEqual((after["overlap_ticks"], after["serialized_ticks"]), (20, 56))
            wrong = bad["overlap"][method]
            self.assertEqual((wrong["prefetches"], wrong["prefetch_hits"], wrong["victim_hits"]), (4, 0, 4))
            self.assertEqual(wrong["ticks"]-bad["prediction"][method]["ticks"], 4)
        two = run(b+b+"output 4 5 6\n")["overlap"]["frequency"]
        self.assertEqual((two["windows"], two["prefetches"]), (8, 4))
        # A seven-tick effective load cannot fit even when the nominal cost is five.
        slow = run(b+"output 4 5\n", 6145)
        self.assertEqual(slow["overlap"]["frequency"]["windows"], 0)
        with self.assertRaisesRegex(ValueError, "three budgets"):
            report(prompt+"output 4\n", 100, 1, 1, 2, self.costs, overlap=True)

    def test_reserved_budget_and_same_card_deadline(self):
        def row(picks):
            return "".join(f"ffn_moe_topk-{i} {picks}\n" for i in range(len(OWNERS)))

        a, b = row("0 1 2 3 4 5"), row("1 2 3 4 5 6")
        prompt = "prompt 1 2\n"+a+a
        def run(suffix, buffers, budgets=(199, 100, 100), load=5):
            return report(prompt+suffix, 100, None, 1, 1, Costs(1, 1, load),
                          budgets=budgets, link=Link(1024, 0), buffers=buffers, predict=True)

        full = (1, 1, 1)
        good = run(a+"output 3 4\n", full)["buffered"]
        empty = run(a+"output 3 4\n", None, (0, 0, 0))
        self.assertEqual(good["used_bytes"], [100]*3)
        self.assertEqual(good["buffer_bytes"], [100]*3)
        self.assertEqual(good["resident_bytes"], [0]*3)
        self.assertEqual(good["prefill"], empty["placements"]["local"]["phases"]["prefill"]["pcie"])
        self.assertEqual(good["prediction"], empty["prediction"])
        # Layers 1, 2 and 4 get a hit. After layer 2's buffer read, only
        # four ticks remain to refill the same slot for layer 3.
        bad = run(b+"output 3 4\n", full)["buffered"]
        exact = run(a+"output 3 4\n", (0, 1, 0), (0, 100, 0), 4)["buffered"]
        for method in ("frequency", "transition"):
            hit = good["overlap"][method]
            self.assertEqual((hit["prefetches"], hit["prefetch_hits"], hit["victim_hits"]), (3, 3, 0))
            self.assertEqual((hit["weight_bytes"], hit["ticks"], hit["serialized_ticks"]), (300, 37, 52))
            miss = bad["overlap"][method]
            self.assertEqual((miss["prefetches"], miss["prefetch_hits"], miss["ticks"]), (4, 0, 40))
            self.assertEqual(exact["overlap"][method]["prefetch_hits"], 2)

        ended = run("output 3\n", full)["buffered"]
        self.assertEqual(ended["prefill"]["ticks"], 40)
        self.assertEqual((ended["prediction"], ended["overlap"]), ({}, {}))
        for invalid in ((1, 0), (0, 2, 0), (-1, 0, 0), (0, 0, 1)):
            with self.assertRaisesRegex(ValueError, "buffer"):
                run("output 3\n", invalid, (100, 200, 99))

    def test_pcie_waits_and_ties(self):
        picks = tuple(range(6))
        costs = Costs(1, 4, 6)
        # One miss. CPU work overlaps five hits but still needs two messages.
        # Staging finishes at tick eight. At equal cost keep the warm cache.
        for sync, fills in ((1, 0), (2, 1)):
            layer = Layer(0, [[0, 1, 2, 3, 4], [], []])
            _, timing = layer.route(picks, "pcie", costs, Link(256, sync))
            self.assertEqual(timing["fills"], fills)
            self.assertEqual(list(layer.cache), list(range(fills, fills+5)))

        # Five peer picks hide most of a six-tick staging path. The barrier
        # remains even if the CPU is idle. Do not charge it twice.
        for load, fills in ((5, 1), (6, 0)):
            layer = Layer(0, [[7], [0, 1, 2, 3, 4], []])
            _, timing = layer.route(picks, "pcie", Costs(1, 3, load), Link(256, 9))
            self.assertEqual(timing["fills"], fills)

    def test_remote_bottleneck_and_no_device_slots(self):
        for budgets, parallel, transfer, sync in (
            ((8192, 0, 0), 24, 0, 0),
            ((0, 8192, 0), 24, 7, 2),
            ((0, 0, 0), 36, 7, 2),
        ):
            for layout in self.replay(budgets)["placements"].values():
                for row in layout["phases"]["prefill"].values():
                    self.assertEqual(row["ticks"], parallel+transfer+sync)
                    self.assertEqual(row["parallel_ticks"], parallel)
                    self.assertEqual(row["fill_bytes"], 0)

    def test_only_profile_influences_placement(self):
        def run(ids):
            def row(picks):
                return "".join(f"ffn_moe_topk-{i} {picks}\n" for i in range(len(OWNERS)))
            trace = "prompt 1 2\n"+row("0 1 2 3 4 5")+row(ids)*2+"output 3 4\n"
            return report(trace, 100, None, 1, 2, self.costs,
                          budgets=(300, 200, 100), link=Link(128, 1), joint=True)

        left = run("0 1 2 3 4 5")
        right = run("2 3 4 5 6 7")
        for section in ("placements", "joint"):
            for key, a in left[section].items():
                b = right[section][key]
                self.assertEqual(a["initial"], b["initial"])
                self.assertNotEqual(a["phases"], b["phases"])
                if section == "joint":
                    self.assertEqual(a["profile_ticks"], b["profile_ticks"])

    def test_joint_keeps_prefill_fills_without_reloading(self):
        def row(picks):
            return "".join(f"ffn_moe_topk-{i} {picks}\n" for i in range(len(OWNERS)))

        warm = row("0 1 2 3 4 5")
        misses = row("1 2 3 4 5 6")
        for suffix in ("output 3\n", misses+"output 3 4\n"):
            trace = "prompt 1 2\n"+warm+misses+suffix
            result = report(trace, 100, None, 1, 2, Costs(1, 100, 1),
                            budgets=(100, 0, 0), link=Link(128, 1), joint=True)
            fixed = result["joint"]["fixed"]["phases"]
            pcie = result["joint"]["pcie"]["phases"]
            self.assertEqual(sum(t["fill_bytes"] for t in fixed.values()), 0)
            self.assertEqual(pcie["prefill"]["fill_bytes"], 600)
            if result["decode_positions"]:
                # The last staged expert (6) survives in the only slot.
                self.assertEqual(pcie["decode"]["resident"], 1)
                self.assertEqual(pcie["decode"]["fill_bytes"], 500)
            else:
                self.assertEqual(list(pcie), ["prefill"])
        with self.assertRaisesRegex(ValueError, "three budgets"):
            report(trace, 100, 1, 1, 2, self.costs, joint=True)

    def test_transition_uses_actual_prefill_cache(self):
        result = self.replay()
        switched = result["balanced_to_local"]
        # All six slots are occupied. With LRU both owners finish with 6 and 7,
        # so only the three changed peer slots require transfers.
        self.assertEqual(switched["fixed"]["reloads"], [1, 2, 1])
        self.assertEqual(switched["fixed"]["transition_ticks"], 18)
        self.assertEqual(switched["lru"], dict(prefill_ticks=22, reloads=[0, 2, 1],
                                               reload_bytes=3072, transition_ticks=14,
                                               decode_ticks=18, ticks=54, local_ticks=39,
                                               balanced_ticks=36))
        for policy, row in switched.items():
            for i, n in enumerate(row["reloads"]):
                self.assertLessEqual(n*1024, result["budgets"][i])
            self.assertEqual(row["ticks"], row["prefill_ticks"]+row["transition_ticks"]+
                             row["decode_ticks"])
            local = result["placements"]["local"]["phases"]
            self.assertEqual(row["decode_ticks"], local["decode"][policy]["ticks"])

    def test_transition_is_causal_and_optional(self):
        def run(suffix):
            requests = [("prefill", 0, self.picks)] + [("decode", 0, picks) for picks in suffix]
            result = simulate_three(self.counts, requests, 1024, (2048,)*3, self.costs, Link(256, 2))
            return result["balanced_to_local"]

        self.assertEqual(run([]), {})
        a = run([self.picks[:6]])
        b = run([self.picks[6:], self.picks[:6]])
        for policy in THREE_POLICIES:
            self.assertEqual(a[policy]["reloads"], b[policy]["reloads"])
            self.assertEqual(a[policy]["transition_ticks"], b[policy]["transition_ticks"])
        for row in self.replay((8192, 0, 0))["balanced_to_local"].values():
            self.assertEqual(row["transition_ticks"], 0)
            self.assertEqual(row["ticks"], row["local_ticks"])

    def test_original_slots_and_pinned_peers(self):
        for policy in THREE_POLICIES:
            layer = Layer(1, [[0, 3], [2], [1]])
            for picks in (self.picks, self.picks[::-1]):
                routed, _ = layer.route(picks, policy, self.costs, Link(256, 2))
                actual = sorted((slot, job.expert) for _, job in routed for slot in job.slots)
                self.assertEqual(actual, list(enumerate(picks)))
                for device, job in routed:
                    if job.expert in (0, 1, 3):
                        self.assertEqual(device, 2 if job.expert == 1 else 0)
                self.assertEqual(len(layer.cache), 1)
                self.assertFalse(layer.cache.keys() & layer.peers.keys())
