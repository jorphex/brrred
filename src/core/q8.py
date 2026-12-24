"""Q8_0 reference for the pinned x86 CPU backend."""

import numpy as np


BLOCK = np.dtype([("d", "<f2"), ("q", "i1", 32)])


def encode(values, *, activation):
    x = np.asarray(values, dtype="<f4")
    if not x.ndim or x.shape[-1] % 32 or not np.isfinite(x).all():
        raise ValueError("expected finite whole Q8_0 blocks")
    x = x.reshape(*x.shape[:-1], -1, 32)
    peak = np.max(abs(x), axis=-1)
    result = np.empty(peak.shape, dtype=BLOCK)
    scale = peak / 127
    with np.errstate(over="raise", invalid="raise"):
        result["d"] = scale
        # GGML stores the half scale but computes the quantizer using FP32.
        divisor = peak if activation else scale
        factor = np.divide(127 if activation else 1, divisor,
                           out=np.zeros_like(scale), where=divisor != 0)
        scaled = x * factor[..., None]
        if activation:
            result["q"] = np.rint(scaled)
        else:
            fraction, whole = np.modf(scaled)
            result["q"] = whole + np.copysign(abs(fraction) >= 0.5, scaled)
    return result


class Projection:
    """Packed row-major weights, optionally with a leading expert axis."""

    def __init__(self, blocks):
        if not np.isfinite(blocks["d"]).all():
            raise ValueError("nonfinite Q8_0 scale")
        self.blocks = blocks
        self.nbytes = blocks.nbytes

    def __getitem__(self, expert):
        return Projection(self.blocks[expert])

    def __matmul__(self, vector):
        x = encode(vector, activation=True)
        w = self.blocks
        if w.ndim != 2 or x.shape != (w.shape[1],):
            raise ValueError("Q8_0 projection shape mismatch")
        # Four signed products per AVX2 lane. Emulate one FP32 FMA rounding
        # per block before reducing the high and low halves of the accumulator.
        acc = np.zeros((len(w), 8), dtype="f4")
        for b in range(len(x)):
            products = w["q"][:, b].astype("i4") * x["q"][b]
            groups = products.reshape(len(w), 8, 4).sum(axis=2, dtype="i4")
            d = w["d"][:, b].astype("f4") * np.float32(x["d"][b])
            product = groups * d[:, None].astype("f8")
            total = product + acc
            # The integer times two half scales fits exactly in binary64. If its
            # sum lands on an FP32 midpoint, recover the lost tail with TwoSum.
            # Nonzero sums are multiples of 2^-48, hence normal in binary32.
            midpoint = (total.view("u8") & ((1 << 29) - 1)) == (1 << 28)
            if midpoint.any():
                hi = total[midpoint]
                a = product[midpoint]
                b = hi - a
                tail = (a - (hi - b)) + (acc[midpoint] - b)
                total[midpoint] = np.nextafter(hi, np.where(tail == 0, hi, np.copysign(np.inf, tail)))
            acc[:] = total
        for n in (4, 2, 1):
            acc[:, :n] += acc[:, n:2*n]
        return acc[:, 0]
