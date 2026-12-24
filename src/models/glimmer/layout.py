"""Build the guarded Glimmer tensor indices from its pinned GGUF header."""

from hashlib import sha256
from io import BytesIO
import os

from src.core.gguf import Reader, check


# The launcher separately pins the whole file before device allocation.
HEADERS = {
    2615290976: (4, 13083741, "4126f6685ea6643404d5a6f471e6197189d569955869481943b0ccfdfb400a4b"),
    15686273440: (52, 13123977, "03624cf7dd15359c0e5dd9efcfae92694471e896e0ff41bc01aa506eafb2ddc8"),
}
FIELDS = (
    "attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm",
    "attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
)


class GlimmerReader(Reader):
    max_array = 439802  # inkling2 merge count


def _read(path, headers):
    with path.open("rb") as file:
        size = os.fstat(file.fileno()).st_size
        check(size in headers, "unexpected Glimmer model size")
        count, length, digest = headers[size]
        header = file.read(length)
    check(sha256(header).hexdigest() == digest, "unexpected Glimmer model header")
    reader = GlimmerReader(BytesIO(header), headers_only=True)
    reader.blocks[12] = (256, 144)
    meta, tensors = reader.read(size, 0)
    return size, count, tensors, meta


def layout(path):
    return target(path)[0]


def target(path):
    size, count, tensors, meta = _read(path, HEADERS)
    names = ["token_embd"]
    names.extend(f"blk.{i}.{key}" for i in range(count) for key in FIELDS)
    names.extend(("output_norm", "output"))
    check(len(names) == len(tensors), "unexpected Glimmer tensor count")
    lines = [f"{count} {size}"]
    for name in names:
        tensor = tensors[name + ".weight"]
        lines.append(f"{name} {tensor.offset} {tensor.size}")
    return "\n".join(lines) + "\n", meta

DRAFT = {
    1883980192: (5, 13077904, "1de45d8f5538c23be34e0d5a732c89ef8bc92f15a9d47d6616b8d3b58b1621c3"),
}


def draft_layout(path):
    size, count, tensors, _ = _read(path, DRAFT)
    names = ["selector_predecessor", "selector_successor", "selector_hidden", "fc", "enc.output_norm"]
    names.extend(f"blk.{i}.{key}" for i in range(count) for key in (
        "attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm",
        "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
        "attn_conv_base", "attn_conv_proj", "ffn_conv_base", "ffn_conv_proj",
    ))
    names.append("output_norm")
    check(len(names) == len(tensors), "unexpected Glimmer draft tensor count")
    lines = [f"{count} {size}"]
    for name in names:
        tensor = tensors[name if name.endswith("_base") else name + ".weight"]
        lines.append(f"{name} {tensor.offset} {tensor.size}")
    return "\n".join(lines) + "\n"
