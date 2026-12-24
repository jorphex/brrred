"""One 256-weight block per row of the mixed DeepSeek fixture."""

from functools import cache
from pathlib import Path

import numpy as np

from src.core.gguf import BLOCKS, check


@cache
def grid(name):
    path = Path(__file__).parents[2]/"kernels"/(name+".inc")
    codes = np.fromstring(path.read_text(), dtype="i4", sep=",")
    indices = (codes[:, None] >> (2*np.arange(8))) & 3
    return np.array((-1, 0, 1) if name == "iq1s" else (8, 25, 43), "i2")[indices]


class Matrix:
    def __init__(self, tensor):
        self.kind = tensor.kind
        size = BLOCKS[self.kind][1]
        raw = np.frombuffer(tensor.data, "u1").reshape(-1, size)
        half = raw[:, -2:] if self.kind == 14 else raw[:, :2]
        self.scale = half.view("<f2").astype("f4").reshape(tensor.shape[:-1])
        check(np.isfinite(self.scale).all(), "nonfinite packed scale")
        self.nbytes = len(tensor.data)
        if self.kind == 14:
            low = raw[:, :128].reshape(-1, 2, 2, 32)
            low = np.concatenate((low & 15, low >> 4), axis=2)
            high = raw[:, 128:192].reshape(-1, 2, 1, 32)
            high = (high >> np.array([0, 2, 4, 6], "u1")[:, None]) & 3
            self.adjust = raw[:, 192:208].view("i1").astype("i2")
            values = (low | (high << 4)).reshape(-1, 16, 16)*self.adjust[..., None]
        elif self.kind == 19:
            meta = raw[:, 34:].view("<u2").astype("i4")
            odd = (2*((meta >> 12) & 7)+1).astype("i2")
            self.adjust = (odd*(1-2*(meta >> 15))).reshape(*tensor.shape[:-1], 8)
            high = (meta[..., None] >> (3*np.arange(4))) & 7
            ids = raw[:, 2:34].reshape(-1, 8, 4) | (high << 8)
            values = grid("iq1s")[ids]*odd[..., None, None]
        else:
            groups = raw[:, 2:].reshape(-1, 8, 8)
            meta = groups[..., 4:].view("<u4")
            masks = (meta >> (7*np.arange(4))) & 127
            masks |= (np.bitwise_count(masks) & 1).astype("i8") << 7
            signs = 1-2*((masks[..., None] >> np.arange(8)) & 1).astype("i2")
            odd = (2*(meta >> 28)+1).astype("i2")
            values = grid("iq2xxs")[groups[..., :4]]*signs*odd[..., None]
        self.values = values.reshape(*tensor.shape[:-1], 8, 32)

    def project(self, index, x):
        peak = x[np.argmax(abs(x))]
        factor = np.float32(-127)/peak if peak else np.float32(0)
        q = np.rint(x*factor).astype("i4").reshape(8, 32)
        scale = self.scale[index]*(np.float32(1)/factor if peak else np.float32(0))
        sums = (self.values[index]*q).reshape(-1, 8, 8, 4).sum(axis=(1, 3), dtype="i4")
        if self.kind == 14:
            bias = self.adjust*q.reshape(16, 16).sum(axis=1, dtype="i4")
            sums -= 32*bias.reshape(-1, 8, 2).sum(axis=2, dtype="i4")
        lanes = scale[:, None]*sums.astype("f4")+np.float32(0)
        for n in (4, 2, 1):
            lanes[:, :n] += lanes[:, n:2*n]
        if self.kind == 19:
            bias = (self.adjust[index]*q.sum(axis=1)).sum(axis=1)
            return lanes[:, 0]+np.float32(0.125)*(scale*bias.astype("f4"))
        return lanes[:, 0]*np.float32(0.125 if self.kind == 16 else 1)
