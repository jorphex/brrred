"""Causal, per-layer demand placement in the PCIe simulator."""

from collections import Counter
from copy import copy

from src.models.deepseek.layout import TOP
from src.models.deepseek.placement import _step, _totals


class Demand:
    def __init__(self, experts):
        self.experts = experts
        self.counts = Counter()
        self.recent = Counter()
        self.window = []

    def observe(self, picks):
        self.counts.update(picks)
        self.recent.update(picks)
        self.window.append(picks)
        if len(self.window) > 8:
            self.recent.subtract(self.window.pop(0))

    def rank(self, recent):
        order = sorted(range(self.experts),
                       key=lambda e: (-self.recent[e] if recent else 0, -self.counts[e], e))
        return {e: i for i, e in enumerate(order)}


def admit(layer, picks, rank, costs, link, size):
    """Choose a fill count for the current request and one forecast request."""
    misses = set(picks)-layer.cache.keys()-layer.peers.keys()
    if not misses or not layer.cache:
        return 0
    forecast = tuple(sorted(rank, key=rank.__getitem__)[:TOP])

    def score(n):
        trial = copy(layer)
        trial.cache = layer.cache.copy()
        stats = _totals()
        _step(trial, picks, "pcie", costs, link, size, stats, rank, stage=n)
        current = stats["ticks"]
        _step(trial, forecast, "pcie", costs, link, size, stats, rank)
        return stats["ticks"], current, n

    return min(range(len(misses)+1), key=score)
