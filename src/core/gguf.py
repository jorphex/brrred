"""Bounded GGUF v3 directories and small CPU reference fixtures."""

from dataclasses import dataclass
from io import BytesIO
from math import prod
import os
from pathlib import Path
import re
import stat
import struct
from types import MappingProxyType

import numpy as np

from src.core.q8 import BLOCK


MAX_BYTES = 64 << 20
# ggml type -> (elements, encoded bytes)
BLOCKS = {0: (1, 4), 1: (1, 2), 8: (32, 34), 14: (256, 210), 16: (256, 66), 19: (256, 50)}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Tensor:
    shape: tuple
    kind: int
    data: memoryview

    def packed(self):
        check(self.kind == 8, "expected Q8_0")
        return np.frombuffer(self.data, dtype=BLOCK).reshape(*self.shape[:-1], -1)

    def decode(self):
        if self.kind == 8:
            blocks = self.packed()
            values = blocks["d"].astype("f4")[..., None] * blocks["q"]
        else:
            check(self.kind in (0, 1), "expected floating point or Q8_0")
            values = np.frombuffer(self.data, dtype="<f4" if self.kind == 0 else "<f2")
            values = values.astype("f4", copy=False)
        values = values.reshape(self.shape)
        check(np.isfinite(values).all(), "nonfinite weights")
        values.flags.writeable = False
        return values


@dataclass(frozen=True)
class Descriptor:
    shard: int
    offset: int
    shape: tuple
    kind: int
    size: int


class Reader:
    max_array = 1 << 18

    def __init__(self, src, *, headers_only=False):
        self.src = src
        self.pos = 0
        self.items = 0
        self.blocks = {**BLOCKS, 30: (1, 2)} if headers_only else BLOCKS  # BF16 directory entries
        self.max_items = 1 << (21 if headers_only else 19)

    def take(self, n):
        self.pos += n
        check(self.pos <= MAX_BYTES, "GGUF header too large")
        data = self.src.read(n)
        check(len(data) == n, "truncated GGUF")
        return data

    def get(self, fmt):
        fmt = "<" + fmt
        result = struct.unpack(fmt, self.take(struct.calcsize(fmt)))
        return result[0] if len(result) == 1 else result

    def string(self):
        n = self.get("Q")
        check(n <= 1 << 20, "invalid GGUF string")
        return self.take(n).decode("utf-8")

    def field(self, kind):
        if kind == 8:
            return self.string()
        if kind == 9:
            subtype, n = self.get("IQ")
            self.items += n
            check((subtype in SCALARS or subtype == 8) and n <= self.max_array and self.items <= self.max_items,
                  "invalid metadata array")
            return tuple(self.field(subtype) for _ in range(n))
        check(kind in SCALARS, "unsupported metadata type")
        return self.get(SCALARS[kind])

    def read(self, file_size, shard):
        magic, version, count, keys = self.get("4sIQQ")
        check((magic, version) == (b"GGUF", 3), "expected little-endian GGUF v3")
        check(count <= 4096 and keys <= 4096, "fixture directory too large")
        meta = {}
        for _ in range(keys):
            key = self.string()
            check(key and key not in meta, "empty or duplicate metadata key")
            meta[key] = self.field(self.get("I"))
        align = meta.get("general.alignment", 32)
        check(type(align) is int and 0 < align <= 4096 and not align & (align - 1),
              "bad tensor alignment")
        records = []
        for _ in range(count):
            name = self.string()
            rank = self.get("I")
            check(name and 1 <= rank <= 4, "invalid tensor descriptor")
            shape = tuple(self.get("Q") for _ in range(rank))[::-1]
            kind, offset = self.get("IQ")
            check(kind in self.blocks, f"{name} has unsupported type {kind}")
            block, size = self.blocks[kind]
            check(min(shape) and shape[-1] % block == 0 and offset % align == 0,
                  f"{name} has invalid dimensions or alignment")
            records.append((offset, name, shape, kind, prod(shape) // block * size))
        base = (self.pos + align - 1) // align * align
        tensors = {}
        end = base
        for offset, name, shape, kind, size in sorted(records):
            start = base + offset
            check(name not in tensors and end <= start and start + size <= file_size,
                  f"duplicate, overlapping or truncated tensor {name}")
            end = start + size
            tensors[name] = Descriptor(shard, start, shape, kind, size)
        return meta, tensors


def read_shards(path, *, headers_only):
    first = Path(path)
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", first.name)
    check(not match or match[2] == "00001", "expected first GGUF shard")
    count = int(match[3]) if match else 1
    check(1 <= count <= 16, "invalid fixture shard count")
    remaining = MAX_BYTES
    tensors = {}
    for i in range(count):
        part = first.with_name(f"{match[1]}-{i+1:05}-of-{count:05}.gguf") if match else first
        check(stat.S_ISREG(part.stat().st_mode), "expected regular file")
        # Unbuffered reads stop exactly at the last descriptor, even on large shards.
        with part.open("rb", buffering=0 if headers_only else -1) as src:
            size = os.fstat(src.fileno()).st_size
            if headers_only:
                meta, shard = Reader(src, headers_only=True).read(size, i)
            else:
                check(0 < size <= remaining, "expected small regular fixture files")
                remaining -= size
                raw = src.read(size)
                check(len(raw) == size, "truncated GGUF")
                meta, shard = Reader(BytesIO(raw)).read(size, i)
                data = memoryview(raw)
                shard = {name: Tensor(d.shape, d.kind, data[d.offset:d.offset+d.size])
                         for name, d in shard.items()}
        if i == 0:
            first_meta = MappingProxyType(meta)
        split = {"split.no", "split.count", "split.tensors.count"}
        if count > 1 or split & meta.keys():
            check(all(type(meta.get(key)) is int for key in split)
                  and meta["split.no"] == i and meta["split.count"] == count
                  and meta.get("split.tensors.count") == first_meta.get("split.tensors.count")
                  and meta.get("general.architecture", first_meta.get("general.architecture"))
                  == first_meta.get("general.architecture"), "inconsistent GGUF split")
        check(not tensors.keys() & shard.keys(), "duplicate tensor across shards")
        tensors.update(shard)
    check(tensors and first_meta.get("split.tensors.count", len(tensors)) == len(tensors),
          "incomplete tensor directory")
    return first_meta, MappingProxyType(tensors)


class GGUF:
    def __init__(self, path):
        self.meta, tensors = read_shards(path, headers_only=False)
        self.tensors = tensors
        self.stored_bytes = sum(len(t.data) for t in tensors.values())
        self.decoded_bytes = sum(prod(t.shape) * 4 for t in tensors.values())
        check(self.decoded_bytes <= MAX_BYTES, "decoded weights exceed fixture budget")
