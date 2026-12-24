"""Single reduced DeepSeek V4.1 text graph for bounded CPU comparisons."""

import numpy as np

from src.core.gguf import check
from src.core.q8 import Projection
from src.models.deepseek.packed import Matrix

WIDTH, HEAD, HEADS, ROT = 32, 32, 2, 16
VOCAB, CONTEXT, WINDOW = 263, 64, 8
EXPERTS, TOP = 8, 6
RATIOS = (0, 2, 2, 1, 1)
KV_SOURCES = (1, 3)
INDEX_SOURCES = (1, 3, 4)
INDEX_TOP = 2
BLOCK_SIZE, BLOCKS = 2, 2
STREAMS, ITERS = 4, 20
EPS = np.float32(1e-6)
BASE, COMP_BASE = 10000., 160000.
CLAMP, SCALE = 10., 1.5
ENGRAM = 1
MULT = (1, 3, 5, 7)
SIZES = (17, 19, 23, 29, 31, 37)
OFFSETS = tuple(sum(SIZES[:i]) for i in range(len(SIZES)))
TOKEN_MAP = tuple(i % 193 for i in range(VOCAB))
PAD = 2

CONFIG = {
    "context_length": CONTEXT, "embedding_length": WIDTH, "block_count": len(RATIOS),
    "feed_forward_length": WIDTH, "expert_feed_forward_length": WIDTH,
    "expert_count": EXPERTS, "expert_used_count": TOP, "expert_shared_count": 1,
    "expert_gating_func": 4, "expert_weights_norm": True, "expert_weights_scale": SCALE,
    "swiglu_clamp_exp": CLAMP, "hash_layer_count": 0,
    "attention.head_count": HEADS, "attention.head_count_kv": 1, "attention.key_length": HEAD,
    "attention.value_length": HEAD, "attention.layer_norm_rms_epsilon": float(EPS),
    "attention.q_lora_rank": WIDTH, "attention.output_group_count": HEADS,
    "attention.output_lora_rank": WIDTH, "attention.sliding_window": WINDOW,
    "rope.dimension_count": ROT, "rope.freq_base": BASE, "attention.compress_rope_freq_base": COMP_BASE,
    "attention.compress_ratios": RATIOS, "attention.kv_source_layers": KV_SOURCES,
    "attention.indexer.source_layers": INDEX_SOURCES, "attention.indexer.head_count": HEADS,
    "attention.indexer.key_length": HEAD, "attention.indexer.top_k": INDEX_TOP,
    "attention.indexer.candidate_source_layer": KV_SOURCES[-1],
    "attention.indexer.candidate_top_k_blocks": BLOCKS,
    "attention.indexer.candidate_block_size": BLOCK_SIZE,
    "hyper_connection.count": STREAMS, "hyper_connection.sinkhorn_iterations": ITERS,
    "hyper_connection.epsilon": float(EPS), "ple.layers": (ENGRAM,), "ple.ngram_size": len(MULT),
    "ple.heads_per_ngram": 2, "embedding_length_per_layer_input": 16,
    "ple.layer_multipliers": MULT, "ple.head_offsets": OFFSETS, "ple.head_vocab_sizes": SIZES,
    "engram.pad_token_id": PAD, "engram.token_map": TOKEN_MAP,
}


def config(width):
    return dict(CONFIG, embedding_length=width, feed_forward_length=width, expert_feed_forward_length=width)


def mixed_kind(name):
    if name.endswith("_shexp.weight"):
        return 14
    if name.endswith("_exps.weight"):
        return 16 if name.endswith("_down_exps.weight") and int(name.split(".")[1])%2 else 19
    return 0


def shapes(d=WIDTH):
    h = STREAMS
    result = {"token_embd.weight": (VOCAB, d), "output_norm.weight": (d,),
              "output.weight": (VOCAB, d), "per_layer_token_embd.weight": (sum(SIZES), 16)}
    for i, ratio in enumerate(RATIOS):
        layer = {
            "attn_norm": (d,), "attn_sinks": (HEADS,), "attn_q_a": (HEAD, d),
            "attn_q_a_norm": (HEAD,), "attn_q_b": (HEADS*HEAD, HEAD), "attn_kv": (HEAD, d),
            "attn_kv_a_norm": (HEAD,), "attn_output_a": (HEADS, HEAD, HEAD),
            "attn_output_b": (d, HEADS*HEAD), "ffn_norm": (d,), "ffn_gate_inp": (EXPERTS, d),
        }
        for op in ("attn", "ffn"):
            n = h*(h+2)
            layer[f"hc_{op}_fn"] = (n, h*d)
            layer[f"hc_{op}_base"] = (n,)
            layer[f"hc_{op}_scale"] = (3,)
        for op in ("gate", "up", "down"):
            layer[f"ffn_{op}_exps"] = (EXPERTS, d, d)
            layer[f"ffn_{op}_shexp"] = (d, d)
        if i == ENGRAM:
            layer["engram_kv"] = ((h+1)*d, len(SIZES)*16)
            layer["engram_gate"] = (h, d)
        if i in KV_SOURCES:
            layer["attn_compressor_kv"] = (HEAD, d)
            layer["attn_compressor_norm"] = (HEAD,)
            if ratio > 1:
                layer["attn_compressor_gate"] = (HEAD, d)
            layer["indexer.attn_k"] = (HEAD, HEAD)
            layer["indexer.k_norm"] = (HEAD,)
        if i in INDEX_SOURCES:
            layer["indexer.attn_q_b"] = (HEADS*HEAD, HEAD)
            layer["indexer.proj"] = (HEADS, d)
        result.update({f"blk.{i}.{key}.weight": shape for key, shape in layer.items()})
        result[f"blk.{i}.exp_probs_b.bias"] = (EXPERTS,)
    return result


def packable(name, shape):
    return len(shape) >= 2 and shape[-1] % 32 == 0 and not name.endswith(".engram_gate.weight")


class Layout:
    context = CONTEXT
    vocab = VOCAB

    def load(self, file):
        meta = file.meta
        params = {k.removeprefix("deepseek41."): v for k, v in meta.items()
                  if k.startswith("deepseek41.")}
        width = params.get("embedding_length")
        check(width in (WIDTH, 256), "unsupported DeepSeek fixture width")
        check(meta.get("general.architecture") == "deepseek41" and params == config(width)
              and all(type(params[k]) is type(v) and
                      (not isinstance(v, tuple) or type(params[k][0]) is int)
                      for k, v in CONFIG.items()), "unsupported DeepSeek fixture")
        tokens = meta.get("tokenizer.ggml.tokens")
        check(isinstance(tokens, tuple) and len(tokens) == VOCAB, "wrong vocabulary size")
        expected = shapes(width)
        check(file.tensors.keys() == expected.keys(), "unexpected tensor set")
        weights = {}
        for name, t in file.tensors.items():
            valid = (t.kind == mixed_kind(name) if width == 256 else
                     t.kind == 0 or (t.kind == 8 and packable(name, t.shape)))
            check(t.shape == expected[name] and valid, f"unsupported tensor {name}")
            if t.kind in (14, 16, 19):
                weights[name] = Matrix(t)
            elif t.kind == 8 and name != "token_embd.weight":
                weights[name] = Projection(t.packed())
            else:
                weights[name] = t.decode()
        return weights
