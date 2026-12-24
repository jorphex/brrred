"""Tensor contract for the small text-only qwen4exp reference graph."""

from math import isfinite, prod
from types import MappingProxyType

from src.core.gguf import MAX_BYTES, check
from src.core.q8 import Projection


class Layout:
    def __init__(self, meta):
        check(meta["general.architecture"] == "qwen4exp", "expected qwen4exp")
        p = {k.removeprefix("qwen4exp."): v for k, v in meta.items() if k.startswith("qwen4exp.")}
        self.params = MappingProxyType(p)

        def dim(key):
            n = p[key]
            check(type(n) is int and 0 < n <= 4096, f"invalid tiny model dimension {key}")
            return n

        layers = dim("block_count")
        self.recurrent = p["attention.recurrent_layers"]
        check(layers <= 16 and len(self.recurrent) == layers and set(self.recurrent) <= {0, 1},
              "invalid layer schedule")
        self.context = dim("context_length")
        self.vocab = len(meta["tokenizer.ggml.tokens"])
        check(0 < self.vocab <= 4096 and self.vocab == p.get("vocab_size", self.vocab),
              "invalid vocabulary size")
        self.width = d = dim("embedding_length")
        self.streams = h = dim("hyper_connection.count")
        rank = dim("hyper_connection.low_rank")
        self.eps = p["attention.layer_norm_rms_epsilon"]
        self.base = p["rope.freq_base"]
        check(h > 1 and all(isfinite(x) and x > 0 for x in (self.eps, self.base)),
              "invalid normalization or RoPE parameters")
        self.heads = heads = dim("attention.head_count")
        self.kv = kv = dim("attention.head_count_kv")
        self.head = a = dim("attention.key_length")
        check(heads % kv == 0 and a % 2 == 0 and dim("attention.value_length") == a
              and dim("rope.dimension_count") == a and p.get("rope.scaling.factor", 1) in (0, 1),
              "only full-width rotary is supported")
        ratios = p.get("attention.compress_ratios", (0,)*layers)
        self.index_top = dim("attention.indexer.top_k")
        check(isinstance(ratios, tuple) and len(ratios) == layers and all(
            type(r) is int and (r == 0 or (r > 1 and self.index_top % r == 0))
            for r in ratios) and len(set(ratios) - {0}) <= 1, "invalid indexer pools")
        check(not any(ratios) or any(r and not rec for r, rec in zip(ratios, self.recurrent)),
              "no attention layer uses the indexer pools")
        self.ratios = ratios
        self.groups = groups = dim("ssm.group_count")
        self.vheads = vheads = dim("ssm.time_step_rank")
        self.state = s = dim("ssm.state_size")
        conv = dim("ssm.conv_kernel")
        check(vheads % groups == 0 and dim("ssm.inner_size") == s*vheads,
              "inconsistent recurrent heads")
        channels = (2*groups + vheads)*s
        experts = dim("expert_count")
        self.top = dim("expert_used_count")
        check(self.top <= experts and not p.get("leading_dense_block_count")
              and not p.get("nextn_predict_layers"), "unsupported expert or MTP layout")
        ff = dim("expert_feed_forward_length")
        shared = dim("expert_shared_feed_forward_length")

        self.ple, = p["ple.layers"]
        self.ngram = n = dim("ple.ngram_size")
        self.per_gram = dim("ple.heads_per_ngram")
        count = (n-1)*self.per_gram
        part = dim("embedding_length_per_layer_input")
        kernel = dim("ple.conv_kernel")
        offsets, sizes = p["ple.head_offsets"], p["ple.head_vocab_sizes"]
        multipliers = p["ple.layer_multipliers"]
        check(all(isinstance(values, tuple) and all(type(x) is int for x in values)
                  for values in (offsets, sizes, multipliers))
              and type(p["ple.eos_token_id"]) is int, "expected integer PLE hash metadata")
        check(type(self.ple) is int and 0 <= self.ple < layers and self.recurrent[self.ple]
              and 2 <= n <= 16 and count*part == d and len(multipliers) == n
              and len(offsets) == len(sizes) == count and min(offsets) >= 0 and min(sizes) > 0
              and 0 <= p["ple.eos_token_id"] < self.vocab, "invalid PLE")
        rows = max(i + size for i, size in zip(offsets, sizes))
        self.weights = {"token_embd.weight": (self.vocab, d), "output.weight": (self.vocab, d),
                        "per_layer_token_embd.weight": (rows, part)}
        self.buffers = {"ple": ((kernel-1)*n, h*d)}

        def mixer(prefix, inject=True):
            self.weights[prefix + "_norm.weight"] = (h, d)
            self.weights[prefix + "_down.weight"] = (rank, h*d)
            self.weights[prefix + "_up.weight"] = (h*d, rank)
            if inject:
                self.weights[prefix + "_inject.weight"] = (h, h*d)

        mixer("output_hc", False)
        for i, recurrent in enumerate(self.recurrent):
            prefix = f"blk.{i}."
            mixer(prefix + "hc_attn")
            mixer(prefix + "hc_ffn")
            shapes = {
                "ffn_gate_inp": (experts, d), "ffn_gate_up_exps": (experts, 2*ff, d),
                "ffn_down_exps": (experts, d, ff), "ffn_gate_inp_shexp": (d,),
                "ffn_gate_shexp": (shared, d), "ffn_up_shexp": (shared, d),
                "ffn_down_shexp": (d, shared),
            }
            if i == self.ple:
                shapes.update(ple_key=(h*d, d), ple_value=(d, d), ple_norm_key=(h, d),
                              ple_norm_query=(h, d), ple_norm_conv=(h, d),
                              ple_conv1d=(h*d, 1, kernel))
            if recurrent:
                shapes.update(attn_qkv=(channels, d), attn_gate=(s*vheads, d),
                              ssm_alpha=(vheads, d), ssm_beta=(vheads, d),
                              ssm_conv1d=(channels, conv), ssm_norm=(s,), ssm_out=(d, s*vheads))
                self.weights[prefix + "ssm_a"] = (vheads,)
                self.weights[prefix + "ssm_dt.bias"] = (vheads,)
                self.buffers[prefix + "conv"] = (conv-1, channels)
                self.buffers[prefix + "delta"] = (vheads, s, s)
            else:
                idx = dim("attention.indexer.key_length")
                if ratio := self.ratios[i]:
                    check(idx == a, "expected full-width indexer heads")
                    self.buffers[prefix + "pools"] = ((self.context+ratio-1)//ratio, idx)
                shapes.update(attn_q=(heads*2*a, d), attn_k=(kv*a, d), attn_v=(kv*a, d),
                              attn_q_norm=(a,), attn_k_norm=(a,), attn_output=(d, heads*a))
                shapes.update({"indexer.q_proj": (dim("attention.indexer.head_count")*idx, d),
                               "indexer.k_proj": (idx, d), "indexer.q_norm": (idx,),
                               "indexer.k_norm": (idx,)})
                self.buffers[prefix + "kv"] = (2, self.context, kv, a)
            self.weights.update({prefix + name + ".weight": shape for name, shape in shapes.items()})
        self.state_bytes = 4 * sum(prod(shape) for shape in self.buffers.values())
        check(self.state_bytes <= MAX_BYTES and
              4 * sum(prod(s) for s in self.weights.values()) <= MAX_BYTES,
              "tiny model budget exceeded")

    def load(self, file):
        for name, shape in self.weights.items():
            check(name in file.tensors and file.tensors[name].shape == shape,
                  f"missing or misshaped {name}")
        result = {}
        for name, shape in self.weights.items():
            t = file.tensors[name]
            matrix = len(shape) >= 2 and not any(k in name for k in ("norm", "conv1d", "embd"))
            result[name] = Projection(t.packed()) if matrix and t.kind == 8 else t.decode()
        scale = "per_layer_token_embd.scale"
        if scale in file.tensors:
            check(file.tensors[scale].shape == (1,), "invalid PLE scale")
            result[scale] = file.tensors[scale].decode()
        return MappingProxyType(result)
