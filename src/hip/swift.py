"""Validate the Swift Q8_0 short-context target before opening any HIP device."""

from itertools import accumulate

from src.core.gguf import check, read_shards


def target(first, *, indexed=False):
    meta, tensors = read_shards(first, headers_only=True)
    check(meta["general.architecture"] == "qwen4exp" and meta["split.count"] == 2, "Swift shards")
    m = {k.removeprefix("qwen4exp."): v for k, v in meta.items() if k.startswith("qwen4exp.")}
    schedule = (True, True, True, False)*10 + (False,)
    for key, expected in {
        "block_count": 41, "nextn_predict_layers": 1, "embedding_length": 2048,
        "attention.recurrent_layers": schedule, "attention.head_count": 16, "attention.head_count_kv": 2,
        "attention.key_length": 256, "attention.value_length": 256, "rope.dimension_count": 64,
        "rope.freq_base": 10000000, "attention.indexer.top_k": 2048,
        "attention.compress_ratios": tuple(0 if v else 4 for v in schedule),
        "expert_count": 256, "expert_used_count": 8, "hyper_connection.count": 4,
        "hyper_connection.low_rank": 256, "ssm.conv_kernel": 4, "ssm.time_step_rank": 32,
        "ssm.state_size": 128, "ssm.group_count": 16, "ssm.inner_size": 4096,
        "ple.layers": (1,), "ple.ngram_size": 3, "ple.heads_per_ngram": 8, "ple.conv_kernel": 4,
        "embedding_length_per_layer_input": 128, "attention.layer_norm_rms_epsilon": 9.999999974752427e-7,
    }.items():
        check(m.get(key) == expected, f"Swift {key}")

    if indexed:
        for key, expected in (("attention.indexer.head_count", 4), ("attention.indexer.key_length", 128)):
            check(m.get(key) == expected, f"Swift {key}")

    active = {}
    device = [0, 0]

    def add(name, shape, kind=8, owner=None):
        check(name in tensors, f"missing Swift tensor {name}")
        d = tensors[name]
        check((d.shape, d.kind, d.shard) == (shape, kind, int(name == "per_layer_token_embd.weight")),
              f"Swift tensor {name}")
        active[name] = d
        if owner is not None:
            device[owner] += d.size

    add("token_embd.weight", (248320, 2048))
    add("per_layer_token_embd.weight", (160003584, 128))
    add("output.weight", (248320, 2048), owner=1)
    add("output_hc_down.weight", (256, 8192), owner=1)
    add("output_hc_norm.weight", (8192,), 0, 1)
    add("output_hc_up.weight", (8192, 256), owner=1)

    def layer(name, shape, kind=8):
        add(f"blk.{i}.{name}", shape, kind, i//20)

    for i in range(40):
        if i == 1:
            layer("ple_key.weight", (8192, 2048))
            layer("ple_value.weight", (2048, 2048))
            layer("ple_conv1d.weight", (8192, 4), 1)
            for norm in ("key", "query", "conv"):
                layer(f"ple_norm_{norm}.weight", (8192,), 0)
        for part in ("attn", "ffn"):
            layer(f"hc_{part}_down_inject.weight", (260, 8192))
            layer(f"hc_{part}_norm.weight", (8192,), 0)
            layer(f"hc_{part}_up.weight", (8192, 256))
        layer("ffn_gate_inp.weight", (256, 2048), 0)
        layer("ffn_gate_inp_shexp.weight", (2048,), 0)
        for key in ("up", "gate", "down"):
            shape = (2048, 512) if key == "down" else (512, 2048)
            layer(f"ffn_{key}_exps.weight", (256, *shape))
            layer(f"ffn_{key}_shexp.weight", shape)
        if schedule[i]:
            layer("attn_qkv_gate.weight", (12288, 2048))
            layer("ssm_beta_alpha.weight", (64, 2048))
            layer("ssm_out.weight", (2048, 4096))
            layer("ssm_a", (32,), 0)
            layer("ssm_dt.bias", (32,), 0)
            layer("ssm_norm.weight", (128,), 0)
            layer("ssm_conv1d.weight", (8192, 4), 0)
        else:
            layer("attn_q.weight", (8192, 2048))
            layer("attn_output.weight", (2048, 4096))
            for key in ("k", "v"):
                layer(f"attn_{key}.weight", (512, 2048))
            for key in ("q", "k"):
                layer(f"attn_{key}_norm.weight", (256,), 0)

            if indexed:
                for part, width in (("q", 512), ("k", 128)):
                    layer(f"indexer.{part}_proj.weight", (width, 2048), 30)
                    layer(f"indexer.{part}_norm.weight", (128,), 0)

    # Through 2048 positions every visible pool fits. Layer 40 belongs to MTP.
    excluded = ("blk.40.", *(f"blk.{j}.indexer." for j in range(3, 40, 4)))
    if indexed:
        excluded = ("blk.40.",)
    for name in tensors.keys() - active.keys():
        check(name.startswith(excluded), f"unhandled Swift tensor {name}")
    offsets, sizes = m["ple.head_offsets"], m["ple.head_vocab_sizes"]
    check(len(sizes) == 16 and min(sizes) > 0 and sum(sizes) <= 160003584 and
          offsets == tuple(accumulate(sizes[:-1], initial=0)), "Swift PLE ranges")
    check(0 <= m["ple.eos_token_id"] < 248320, "Swift PLE EOS")
    ple = [m["ple.eos_token_id"], *m["ple.layer_multipliers"], *offsets, *sizes]
    check(len(ple) == 36 and all(type(v) is int and 0 <= v < 2**64 for v in ple), "Swift PLE metadata")
    return active, ple, device


def write_index(first, out, *, indexed=False):
    active, ple, device = target(first, indexed=indexed)
    print(*ple, file=out)
    for name, d in sorted(active.items()):
        print(name, d.shard, d.offset, d.size, d.kind, file=out)
    return device
