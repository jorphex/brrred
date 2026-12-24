"""Generate a small hybrid GGUF locally. No checkpoints or model downloads."""

import argparse
import struct

import numpy as np

from src.models.qwen4 import dflash
from src.models.qwen4.layout import Layout
from src.core.q8 import encode


def string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def field(value, key):
    if isinstance(value, str):
        return 8, string(value)
    if isinstance(value, tuple):
        kind, _ = field(value[0], key)
        return 9, struct.pack("<IQ", kind, len(value)) + b"".join(field(v, key)[1] for v in value)
    if type(value) is bool:
        return 7, struct.pack("<?", value)
    if isinstance(value, float):
        return 6, struct.pack("<f", value)
    if key in ("tokenizer.ggml.token_type", "split.tensors.count",
               "deepseek41.attention.indexer.candidate_source_layer"):
        return 5, struct.pack("<i", value)
    if key.endswith(("head_offsets", "head_vocab_sizes", "layer_multipliers")):
        return 10, struct.pack("<Q", value)
    if key.startswith("split.") and key != "split.tensors.count":
        return 2, struct.pack("<H", value)
    return 4, struct.pack("<I", value)


def pack(meta, tensors):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta)))
    for name, value in meta.items():
        kind, data = field(value, name)
        header += string(name) + struct.pack("<I", kind) + data
    payload = bytearray()
    for name, (shape, kind, data) in tensors.items():
        payload += bytes(-len(payload) % 32)
        header += string(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q"*len(shape) + "IQ", *shape[::-1], kind, len(payload))
        payload += data
    return bytes(header) + bytes(-len(header) % 32) + payload


def metadata():
    # A complete byte alphabet with a few Qwen-style merges and control IDs.
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    vocab = tuple(map(chr, printable + list(range(256, 512-len(printable)))))
    vocab += ("he", "hel", "hell", "hello", "Ġhello", "<|start|>", "<|end|>")
    meta = {
        "general.architecture": "qwen4exp", "general.name": "tiny",
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.tokens": vocab, "tokenizer.ggml.token_type": (1,)*261 + (3, 3),
        "tokenizer.ggml.merges": ("h e", "he l", "hel l", "hell o", "Ġ hello"),
        "tokenizer.ggml.bos_token_id": 261, "tokenizer.ggml.eos_token_id": 262,
        "tokenizer.ggml.add_bos_token": False, "tokenizer.ggml.add_eos_token": False,
    }
    params = {
        "context_length": 64, "embedding_length": 64, "block_count": 2,
        "feed_forward_length": 64, "expert_count": 4, "expert_used_count": 2,
        "expert_feed_forward_length": 64, "expert_shared_feed_forward_length": 32,
        "attention.head_count": 2, "attention.head_count_kv": 1, "attention.key_length": 32,
        "attention.value_length": 32, "attention.layer_norm_rms_epsilon": 1e-5,
        "attention.recurrent_layers": (True, False), "attention.indexer.head_count": 2,
        "attention.indexer.key_length": 32, "attention.indexer.top_k": 256,
        "rope.dimension_count": 32, "rope.dimension_sections": (8, 8, 8, 8),
        "rope.freq_base": 10000.0, "hyper_connection.count": 4, "hyper_connection.low_rank": 8,
        "ssm.conv_kernel": 4, "ssm.inner_size": 256, "ssm.state_size": 128,
        "ssm.time_step_rank": 2, "ssm.group_count": 2,
        "ple.layers": (0,), "ple.ngram_size": 3, "ple.heads_per_ngram": 2,
        "ple.conv_kernel": 4, "ple.eos_token_id": 262, "embedding_length_per_layer_input": 16,
        "ple.layer_multipliers": (1, 3, 5), "ple.head_offsets": (0, 263, 526, 789),
        "ple.head_vocab_sizes": (263,)*4,
    }
    meta.update({"qwen4exp." + k: v for k, v in params.items()})
    return meta


def tiny_parts(q8=False, *, sparse=False, context=64):
    meta = metadata()
    meta["qwen4exp.context_length"] = context
    if sparse:
        meta["qwen4exp.attention.compress_ratios"] = (0, 4)
        meta["qwen4exp.attention.indexer.top_k"] = 8
    rng = np.random.default_rng(123)
    tensors = {}
    for name, shape in Layout(meta).weights.items():
        w = rng.normal(0, 0.1, shape).astype("<f4")
        if "norm" in name:
            w += 1
        if name.endswith("ssm_a"):
            w -= 1
        if q8 and len(shape) >= 2 and shape[-1] % 32 == 0 and "norm" not in name:
            tensors[name] = shape, 8, encode(w, activation=False).tobytes()
        else:
            tensors[name] = shape, 0, w.tobytes()
    return meta, tensors


def tiny(q8=False, **options):
    return pack(*tiny_parts(q8, **options))


def draft_parts(q8=False):
    meta = {k: v for k, v in metadata().items() if k.startswith("tokenizer.")}
    meta.update({"general.architecture": "dflash", "general.name": "tiny-dflash2",
                 "tokenizer.ggml.mask_token_id": 261})
    meta.update({"dflash." + k: v for k, v in dflash.CONFIG.items()})
    rng = np.random.default_rng(456)
    tensors = {}
    for name, shape in dflash.shapes(len(meta["tokenizer.ggml.tokens"])).items():
        scale = 0.3 if name.startswith("selector_") else 0.04
        w = rng.normal(0, scale, shape).astype("<f4")
        if name.endswith("_conv_base"):
            w[:, 0] += 1
        if "norm" in name:
            w += 1
        if q8 and w.ndim == 2 and shape[-1] % 32 == 0:
            tensors[name] = shape, 8, encode(w, activation=False).tobytes()
        else:
            tensors[name] = shape, 0, w.tobytes()
    return meta, tensors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--q8", action="store_true")
    parser.add_argument("--draft", action="store_true", help="write the paired DFlash2 fixture")
    args = parser.parse_args()
    with open(args.path, "xb") as dest:
        dest.write(pack(*draft_parts(args.q8)) if args.draft else tiny(args.q8))
