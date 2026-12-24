"""Header checks for the RadixArk Qwen4-35B DFlash2 Q8_0 companion."""

from src.core.gguf import check, read_shards

TAPS = (20, 24, 28, 32, 36)
CONFIG = {
    "block_count": 5, "context_length": 1048576, "embedding_length": 2048,
    "feed_forward_length": 6144, "attention.head_count": 16, "attention.head_count_kv": 2,
    "attention.key_length": 128, "attention.value_length": 128, "attention.causal": True,
    "attention.layer_norm_rms_epsilon": 9.999999974752427e-7,
    "attention.sliding_window": 2048, "attention.sliding_window_pattern": (True,)*5,
    "rope.freq_base": 10000000.0, "rope.dimension_count": 128,
    "rope.dimension_sections": (64, 0, 0, 0), "block_size": 8, "target_layers": TAPS,
    "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
    "logit_scale": 1.0,
}


def shapes():
    yield "fc.weight", (2048, 10240)
    yield "enc.output_norm.weight", (2048,)
    yield "output_norm.weight", (2048,)
    yield "selector_hidden.weight", (256, 2048)
    yield "selector_predecessor.weight", (248320, 256)
    yield "selector_successor.weight", (248320, 256)
    for i in range(5):
        prefix = f"blk.{i}."
        for op in ("attn", "ffn"):
            yield prefix + op + "_norm.weight", (2048,)
            yield prefix + op + "_conv_proj.weight", (512, 2048)
            yield prefix + op + "_conv_base", (2, 2, 2048)
        for op in ("q", "k"):
            yield prefix + f"attn_{op}_norm.weight", (128,)
        for op in ("q", "output", "k", "v"):
            yield prefix + f"attn_{op}.weight", (256 if op in ("k", "v") else 2048, 2048)
        yield prefix + "ffn_gate.weight", (6144, 2048)
        yield prefix + "ffn_up.weight", (6144, 2048)
        yield prefix + "ffn_down.weight", (2048, 6144)


def draft(path, target_meta):
    """Bind to the already validated Swift target, which supplies both embedding and LM head."""
    meta, tensors = read_shards(path, headers_only=True)
    check(meta["general.architecture"] == "dflash" and target_meta["general.architecture"] == "qwen4exp",
          "Swift DFlash2 architecture")
    config = {k[7:]: v for k, v in meta.items() if k.startswith("dflash.")}
    check(config == CONFIG and all(type(config[k]) is type(v) and
          (not isinstance(v, tuple) or type(config[k][0]) is type(v[0])) for k, v in CONFIG.items()),
          "Swift DFlash2 configuration")
    for field in ("model", "pre", "tokens", "token_type", "merges", "eos_token_id", "padding_token_id",
                  "add_bos_token", "add_eos_token"):
        key = "tokenizer.ggml." + field
        check(meta[key] == target_meta[key], f"Swift DFlash2 {key}")
    check(meta["tokenizer.ggml.mask_token_id"] == 248077, "Swift DFlash2 mask")
    layout = dict(shapes())
    check(tensors.keys() == layout.keys(), "Swift DFlash2 tensor set")
    for name, shape in layout.items():
        d = tensors[name]
        kind = 8 if len(shape) == 2 else 0
        check((d.shape, d.kind, d.shard) == (shape, kind, 0), f"Swift DFlash2 tensor {name}")
    return tensors


def write_draft_index(path, target_meta, out):
    tensors = draft(path, target_meta)
    for name, tensor in sorted(tensors.items(), key=lambda item: item[1].offset):
        print(name, tensor.kind, tensor.offset, tensor.size, file=out)
