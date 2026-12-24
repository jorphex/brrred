from collections import Counter, OrderedDict
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from tiny import pack
from tiny_deepseek import parts

from benchmarks.deepseek import report, routes
from src.models.deepseek.adaptive import Demand, admit
from src.models.deepseek.balance import dispatch
from src.models.deepseek.layout import CLAMP, EPS, RATIOS, TOP
from src.models.deepseek.model import Model
from src.models.deepseek.optimal import optimal, priorities
from src.models.deepseek.placement import Layer, Link, OWNERS, THREE_POLICIES, forecasts, joint_placement, placement
from src.models.qwen4.model import dot, expf, rms

from src.models.deepseek.residency import Costs, replay, schedule, simulate, simulate_maya


class ReplayTests(unittest.TestCase):
    def test_equal_budget(self):
        data = (struct.pack("<4i", ord("P"), 0, 1, 1) +
                struct.pack("<3i", ord("P"), 1, 0) +
                struct.pack("<8i4B", ord("R"), 0, 4, 1, 1, 2, 2, 2, 1, 0, 0, 1) +
                struct.pack("<5iB", ord("R"), 1, 1, 1, 2, 0))
        self.assertEqual(replay(data, 256), {"budget_bytes": 256, "selections": 5,
                                             "recorded_hits": 2, "fixed_hits": 1,
                                             "lru_hits": 3, "lru_fill_bytes": 256})
        with self.assertRaisesRegex(ValueError, "truncated"):
            replay(data[:-1], 256)
        with self.assertRaisesRegex(ValueError, "selection"):
            replay(data[:-1] + b"\x02", 256)


class ScheduleTests(unittest.TestCase):
    costs = Costs(device=1, cpu=4, load=3)

    def test_rank_requires_equal_cost_pcie_jobs(self):
        for policy, picks in (("fixed", (0, 1, 2)), ("pcie", (0, 1, 1, 1, 1, 1, 2))):
            cache = OrderedDict.fromkeys([6, 7])
            with self.assertRaisesRegex(ValueError, "single-pick PCIe"):
                schedule(cache, picks, policy, Costs(1, 100, 4), rank=dict(enumerate(range(8))))
            self.assertEqual(list(cache), [6, 7])

    def test_groups_and_release(self):
        picks = (1, 2, 2, 0, 3, 4)
        for policy, expected, final in (
            ("fixed", (16, 0, 14, 0, 0), [1, 0]),
            ("lru", (11, 5, 0, 3, 10), [3, 4]),
            ("split", (8, 2, 2, 1, 4), [0, 2]),
        ):
            cache = OrderedDict.fromkeys([0, 1])
            jobs, times = schedule(cache, picks, policy, self.costs)
            # Both slots start busy. Transfers finish at ticks 4, 7, 10.
            # Staging just expert 2 ties staging 2 and 3, with one less copy.
            self.assertEqual(times, dict(zip(("ticks", "copy_wait_ticks", "cpu_tail_ticks", "fills", "dma_end"),
                                             expected)))
            self.assertEqual(list(cache), final)
            self.assertEqual(sorted((s, job.expert) for job in jobs for s in job.slots),
                             list(enumerate(picks)))
            self.assertEqual(len(jobs), len(set(picks)))

    def test_overlap_and_phase_carry(self):
        requests = [("prefill", 0, (1, 2, 1, 1, 2)), ("decode", 0, (2,)), ("decode", 1, (2,))]
        result = simulate({0: [0, 1], 1: []}, requests, 100, self.costs)
        self.assertEqual(result["budget_bytes"], 200)
        for policy in ("split", "lru"):
            self.assertEqual(result["phases"]["prefill"][policy],
                             dict(resident=3, staged=2, cpu=0, fill_bytes=100, ticks=5,
                                  copy_wait_ticks=0, cpu_tail_ticks=0))
            self.assertEqual(result["phases"]["decode"][policy],
                             dict(resident=1, staged=0, cpu=1, fill_bytes=0, ticks=5,
                                  copy_wait_ticks=0, cpu_tail_ticks=4))
        self.assertEqual(result["phases"]["decode"]["fixed"]["cpu"], 2)

    def test_maya_request_boundaries(self):
        header = struct.pack("<4i", ord("P"), 7, 1, 0)
        batch = struct.pack("<6i2B", ord("R"), 7, 2, 1, 1, 1, 0, 0)
        single = struct.pack("<5iB", ord("R"), 7, 1, 1, 1, 0)
        grouped = simulate_maya(header+batch, 256, self.costs)["phases"]["window"]
        separate = simulate_maya(header+single*2, 256, self.costs)["phases"]["window"]
        self.assertEqual(grouped["split"]["ticks"], 5)
        self.assertEqual(separate["split"]["ticks"], 8)
        self.assertEqual(separate["lru"]["resident"], 1)
        self.assertEqual(grouped["lru"]["staged"], 2)
        for bad in (header, header+batch[:-1], header+single+header, bytes((1 << 20)+1)):
            with self.assertRaises(ValueError):
                simulate_maya(bad, 256, self.costs)
        with self.assertRaises(ValueError):
            simulate_maya(header+batch, 256, Costs(1, -1, 5))

    def test_native_trace(self):
        def row(ids):
            return "".join(f"ffn_moe_topk-{i} {ids}\n" for i in range(len(RATIOS)))

        first, later = row("0 1 2 3 4 5"), row("2 3 4 5 6 7")
        trace = "prompt 1 2 3\n"+first+later*3+"output 4 5\n"
        result = report(trace, 10, 2, 1, 2, self.costs)
        self.assertEqual(result["initial"][0], [1, 0])
        self.assertEqual(result["phases"]["prefill"]["fixed"]["resident"], 0)
        self.assertEqual(result["phases"]["decode"]["lru"]["resident"], 10)
        for phase, picks in (("prefill", 60), ("decode", 30)):
            for totals in result["phases"][phase].values():
                self.assertEqual(sum(totals[k] for k in ("resident", "staged", "cpu")), picks)
        for bad in (trace.replace(first, ""), trace.replace("topk-1", "topk-2"),
                    trace.replace("0 1", "0 0"), trace.replace("0 1", "8 1")):
            with self.assertRaises(ValueError):
                routes(bad)

    def test_weighted_outputs_in_original_order(self):
        # Regroup the projections, scatter to original slots, then reduce in router order.
        for q8 in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"tiny.gguf"
                path.write_bytes(pack(*parts(q8)))
                model = Model(path)
            state = model.buffers()
            ids = [259, 220, 64]
            traces = [model.step(t, ids[:p], state) for p, t in enumerate(ids)]
            counts = [Counter(traces[0][f"ffn_moe_topk-{i}"]) for i in range(len(RATIOS))]
            layouts = [placement(counts, (8, 8, 4), local) for local in (True, False)]
            prefix = [[traces[0][f"ffn_moe_topk-{i}"]] for i in range(len(RATIOS))]
            for policy in ("fixed", "pcie"):
                layout, _ = joint_placement(prefix, 1, (8, 8, 4), policy, self.costs,
                                            Link(1024, 2), 3264 if q8 else 12288)
                layouts.append(layout)
            for i in range(len(RATIOS)):
                def w(key):
                    return model.w[f"blk.{i}.{key}.weight"]

                def project(x, group, index):
                    gate = np.minimum(dot(w("ffn_gate_"+group)[index], x), CLAMP)
                    up = np.clip(dot(w("ffn_up_"+group)[index], x), -CLAMP, CLAMP)
                    return dot(w("ffn_down_"+group)[index], gate/(1+expf(-gate))*up)

                inputs = [rms(t[f"hc_ffn_pre-{i}"], w("ffn_norm"), EPS) for t in traces]
                picks = np.concatenate([t[f"ffn_moe_topk-{i}"] for t in traces])
                weights = np.concatenate([t[f"ffn_moe_weights_scaled-{i}"] for t in traces])
                def schedules():
                    for policy in ("fixed", "lru", "split"):
                        jobs, _ = schedule(OrderedDict.fromkeys(range(4)), picks, policy, self.costs)
                        yield jobs
                    for policy in THREE_POLICIES:
                        for layout in layouts:
                            layer = Layer(OWNERS[i], layout[i])
                            routed, _ = layer.route(picks, policy, self.costs, Link(1024, 2))
                            yield [job for _, job in routed]

                    rows = picks.reshape(-1, TOP)
                    balanced = Layer(0, [range(8), [], []])
                    split_jobs = []
                    for pos, row in enumerate(rows):
                        chosen, timing = dispatch(balanced, row, Costs(10, 40, 50), Link(1024, 2), "best")
                        self.assertEqual(timing["moved"], 1)
                        split_jobs.extend(job._replace(slots=[pos*TOP+s for s in job.slots])
                                          for _, job in chosen)
                    yield split_jobs
                    _, predictions = forecasts(rows, 1)
                    for ranks in predictions.values():
                        for mode in ("plain", "replace", "buffer"):
                            layer = Layer(OWNERS[i], layouts[0][i])
                            jobs = []
                            for pos, row in enumerate(rows):
                                buffered = None
                                if pos and mode == "replace":
                                    layer.prefetch(ranks[pos-1], self.costs.load, self.costs)
                                if pos and mode == "buffer":
                                    buffered = layer.candidate(ranks[pos-1])
                                rank = ranks[pos] if pos else None
                                routed, _ = layer.route(row, "pcie", self.costs, Link(1024, 2),
                                                        rank=rank, buffered=buffered)
                                jobs.extend(job._replace(slots=[pos*TOP+s for s in job.slots])
                                            for _, job in routed)
                            yield jobs

                    layer = Layer(OWNERS[i], layouts[0][i])
                    link = Link(1024, 2)
                    routed, _ = layer.route(rows[0], "pcie", self.costs, link)
                    jobs = [job for _, job in routed]
                    size = 3264 if q8 else 12288
                    adaptive = Layer(OWNERS[i], layouts[0][i])
                    demand = Demand(8)
                    online_jobs = []
                    for pos, row in enumerate(rows):
                        demand.observe(row)
                        rank = demand.rank(True) if pos else None
                        n = admit(adaptive, row, rank, self.costs, link, size) if pos else None
                        chosen, _ = adaptive.route(row, "pcie", self.costs, link, rank=rank, stage=n)
                        online_jobs.extend(job._replace(slots=[pos*TOP+s for s in job.slots])
                                           for _, job in chosen)
                    yield online_jobs
                    _, _, path = optimal(layer, rows[1:], self.costs, link, size)
                    for pos, (n, keep) in enumerate(path, 1):
                        routed, _ = layer.route(rows[pos], "pcie", self.costs, link,
                                                rank=priorities(keep), stage=n)
                        jobs.extend(job._replace(slots=[pos*TOP+s for s in job.slots])
                                    for _, job in routed)
                    yield jobs

                for jobs in schedules():
                    terms = [None]*len(picks)
                    for job in jobs:
                        for slot in job.slots:
                            terms[slot] = weights[slot]*project(inputs[slot//TOP], "exps", job.expert)
                    for p, x in enumerate(inputs):
                        total = sum(terms[p*TOP:(p+1)*TOP], np.zeros_like(x))
                        out = total + project(x, "shexp", ...)
                        self.assertEqual(out.tobytes(), traces[p][f"ffn_out-{i}"].tobytes())
