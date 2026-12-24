"""Small deterministic DeepSeek V4.1 GGUF with the shared synthetic vocabulary."""

import argparse

import numpy as np

from src.core.q8 import encode
from src.core.gguf import BLOCKS
from src.models.deepseek.layout import WIDTH, config, mixed_kind, packable, shapes
from tiny import metadata, pack


def parts(q8=False, *, mixed=False):
    if mixed and q8:
        raise ValueError("choose one fixture format")
    width = 256 if mixed else WIDTH
    meta = {k: v for k, v in metadata().items() if k.startswith("tokenizer.")}
    meta.update({"general.architecture": "deepseek41", "general.name": "tiny-deepseek41"})
    meta.update({"deepseek41."+key: value for key, value in config(width).items()})
    rng = np.random.default_rng(414)
    tensors = {}
    for name, shape in shapes(width).items():
        kind = mixed_kind(name) if mixed else 0
        if kind:
            # Generate legal packed codes directly, with finite per-block half scales.
            raw = rng.integers(256, size=(*shape[:-1], BLOCKS[kind][1]), dtype="u1")
            scale = raw[..., -2:] if kind == 14 else raw[..., :2]
            peak = {14: 0.000045, 16: 0.001, 19: 0.009}[kind]
            scale.view("<f2")[..., 0] = rng.uniform(-peak, peak, shape[:-1])
            tensors[name] = shape, kind, raw.tobytes()
            continue
        w = rng.normal(0, 0.04 if mixed else 0.09, shape).astype("f4")
        if "norm" in name or "_scale" in name:
            w += 1
        if q8 and packable(name, shape):
            tensors[name] = shape, 8, encode(w, activation=False).tobytes()
        else:
            tensors[name] = shape, 0, w.tobytes()
    return meta, tensors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--q8", action="store_true")
    modes.add_argument("--mixed", action="store_true")
    args = parser.parse_args()
    with open(args.path, "xb") as file:
        file.write(pack(*parts(args.q8, mixed=args.mixed)))
