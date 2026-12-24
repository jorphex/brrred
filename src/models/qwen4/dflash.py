"""Bounded DFlash2 reference for the two-block Qwen4 target."""

import numpy as np

from src.core.gguf import GGUF, check
from src.core.q8 import Projection
from src.models.qwen4.model import (
    avx_exp, cpu_top_k, dot, normalize_attention, reduce8, rms, rotary, swiglu,
)


# One explicit fixture profile. Reject other graphs before interpreting their tensors.
LAYERS = 5
TAPS = (0, 1)
WIDTH, HEAD = 64, 32
WINDOW, BLOCK = 8, 8
TOP, RANK = 4, 8
GROUP = 16
EPS, BASE = np.float32(1e-6), 10000000.0
CONFIG = {
    "context_length": 64, "embedding_length": WIDTH, "feed_forward_length": WIDTH,
    "block_count": LAYERS, "block_size": BLOCK, "target_layers": TAPS,
    "attention.head_count": WIDTH//HEAD, "attention.head_count_kv": 1,
    "attention.key_length": HEAD, "attention.value_length": HEAD,
    "attention.causal": True, "attention.layer_norm_rms_epsilon": float(EPS),
    "attention.sliding_window": WINDOW, "attention.sliding_window_pattern": (True,)*LAYERS,
    "rope.dimension_count": HEAD, "rope.freq_base": BASE,
    "selector_rank": RANK, "selector_top_k": TOP, "conv_kernel_size": 2, "conv_group_size": GROUP,
}


def shapes(vocab):
    d = WIDTH
    result = {"fc.weight": (d, len(TAPS)*d), "enc.output_norm.weight": (d,),
              "output_norm.weight": (d,), "selector_predecessor.weight": (vocab, RANK),
              "selector_successor.weight": (vocab, RANK), "selector_hidden.weight": (RANK, d)}
    for i in range(LAYERS):
        prefix = f"blk.{i}."
        for name in ("attn_q", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
            result[prefix + name + ".weight"] = (d, d)
        result[prefix + "attn_q_norm.weight"] = (HEAD,)
        result[prefix + "attn_k.weight"] = (HEAD, d)
        result[prefix + "attn_k_norm.weight"] = (HEAD,)
        result[prefix + "attn_v.weight"] = (HEAD, d)
        for op in ("attn", "ffn"):
            result[prefix + op + "_norm.weight"] = (d,)
            result[prefix + op + "_conv_base"] = (2, 2, d)
            result[prefix + op + "_conv_proj.weight"] = (4*(d//GROUP), d)
    return result


def project(weight, rows):
    # SGEMM needs multiple inputs and complete four-row output tiles.
    if isinstance(weight, Projection) or len(rows) == 1 or len(weight) % 4:
        return np.stack([dot(weight, x) for x in rows])
    # The pinned CPU uses eight-lane SGEMM for batches.
    acc = np.zeros((len(rows), len(weight), 8), "f4")
    for j in range(0, weight.shape[1], 8):
        acc[:] = rows[:, None, j:j+8].astype("f8")*weight[:, j:j+8] + acc
    return reduce8(acc)


def convolve(x, coefficients, side):
    # The dynamic taps depend on the sublayer input on both sides. Padding
    # starts afresh at each anchor, never at the beginning of the prompt.
    taps = coefficients[:, side]
    y = taps[:, 0]*x
    y[1:] += taps[1:, 1]*x[:-1]
    return y


def attention(x, encoded, w, pos):
    def kv(rows):
        k = rms(project(w["attn_k.weight"], rows), w["attn_k_norm.weight"], EPS)
        return k, project(w["attn_v.weight"], rows)

    prefix = len(encoded)
    k, v = [np.concatenate(pair) for pair in zip(kv(encoded), kv(x))]
    q = project(w["attn_q.weight"], x).reshape(len(x), -1, HEAD)
    q = rms(q, w["attn_q_norm.weight"], EPS)
    for i in range(len(k)):
        k[i] = rotary(k[i], pos-prefix+i, BASE)
    y = np.empty_like(q)
    for i, query in enumerate(q):
        end = prefix+i+1
        start = max(0, end-WINDOW)
        queries = rotary(query, pos+i, BASE)
        scores = np.vstack([project(k[start:end], h[None]) for h in queries])
        scores *= 1/np.sqrt(np.float32(HEAD))
        weights = avx_exp(scores - scores.max(axis=1, keepdims=True))
        # Preserve cache alignment for the two eight-lane reductions a
        # sliding window may intersect. Masked cells contribute zero.
        offset = (pos-prefix+start) % 8
        pad = (offset, 16-offset-weights.shape[1])
        cells = np.pad(weights, ((0, 0), pad))
        values = np.pad(v[start:end], (pad, (0, 0)))
        normalize_attention(cells)
        y[i] = project(values.T, cells)
    return project(w["attn_output.weight"], y.reshape(x.shape))


class Draft:
    def __init__(self, path, target):
        file = GGUF(path)
        meta = file.meta
        params = {k[7:]: v for k, v in meta.items() if k.startswith("dflash.")}
        # GGUF arrays are homogeneous. Python equality alone conflates bool and int.
        check(meta["general.architecture"] == "dflash" and params == CONFIG and all(
            type(params[k]) is type(v) and
            (not isinstance(v, tuple) or type(params[k][0]) is type(v[0]))
            for k, v in CONFIG.items()),
              "unsupported DFlash2 fixture")
        c = target.layout
        check(c.width == WIDTH and len(c.recurrent) == len(TAPS) and c.context <= CONFIG["context_length"]
              and meta["tokenizer.ggml.tokens"] == target.meta["tokenizer.ggml.tokens"],
              "draft and target differ")
        self.mask = meta["tokenizer.ggml.mask_token_id"]
        check(type(self.mask) is int and 0 <= self.mask < c.vocab and
              target.meta["tokenizer.ggml.token_type"][self.mask] == 3, "invalid mask token")
        self.target = target
        self.w = {}
        expected = shapes(c.vocab)
        check(file.tensors.keys() == expected.keys(), "unexpected draft tensor set")
        for name, shape in expected.items():
            t = file.tensors[name]
            check(t.shape == shape and (t.kind != 8 or len(shape) == 2), f"invalid {name}")
            self.w[name] = Projection(t.packed()) if t.kind == 8 else t.decode()
        self.layers = [{k.removeprefix(f"blk.{i}."): v for k, v in self.w.items()
                        if k.startswith(f"blk.{i}.")} for i in range(LAYERS)]

    @np.errstate(over="raise", invalid="raise", divide="raise")
    def propose(self, features, anchor, depth, *, trace=None):
        """Predict the tokens after an uncommitted target anchor."""
        c = self.target.layout
        n = len(features)
        check(type(depth) is int and 0 < depth < BLOCK and 0 < n <= c.context-depth-1 and
              features.shape == (n, len(TAPS), WIDTH), "invalid draft block")
        check(type(anchor) is int and 0 <= anchor < c.vocab, "invalid anchor")
        w = self.w
        # Rebuild only the visible prefix. A discarded block never mutates cached state.
        prefix = features[-(WINDOW-1):].reshape(-1, len(TAPS)*WIDTH)
        encoded = rms(project(w["fc.weight"], prefix), w["enc.output_norm.weight"], EPS)
        if trace is not None:
            trace["inp_g_embeddings"] = encoded
        x = self.target.w["token_embd.weight"][[anchor] + [self.mask]*depth]
        for i, layer in enumerate(self.layers):
            for op in ("attn", "ffn"):
                z = rms(x, layer[op + "_norm.weight"], EPS)
                dynamic = project(layer[op + "_conv_proj.weight"], z)
                taps = dynamic.reshape(len(x), 2, 2, WIDTH//GROUP).repeat(GROUP, axis=-1)
                taps += layer[op + "_conv_base"]
                z = convolve(z, taps, 0)
                if trace is not None:
                    trace[f"{op}_conv_in-{i}"] = z
                if op == "attn":
                    y = attention(z, encoded, layer, n)
                else:
                    gate = project(layer["ffn_gate.weight"], z)
                    up = project(layer["ffn_up.weight"], z)
                    y = project(layer["ffn_down.weight"], swiglu(gate, up))
                y = convolve(y, taps, 1)
                if trace is not None:
                    trace[f"{op}_conv_out-{i}"] = y
                x = x + y
        hidden = rms(x, w["output_norm.weight"], EPS)
        logits = project(self.target.w["output.weight"], hidden)
        gate = project(w["selector_hidden.weight"], hidden)[1:]
        check(np.isfinite(logits).all(), "invalid draft logits")
        candidates = np.array([cpu_top_k(row, TOP) for row in logits[1:]])
        prev = w["selector_predecessor.weight"]
        nxt = w["selector_successor.weight"][candidates]
        unary = np.take_along_axis(logits[1:], candidates, axis=1)
        # The anchor has a single predecessor. Subsequent rows use batched
        # eight-lane reductions over all predecessor and successor pairs.
        scores = np.empty((depth, TOP, TOP), "f4")
        scores[0] = dot(nxt[0], prev[anchor] * gate[0])
        pairs = prev[candidates[:-1]] * gate[1:, None]
        scores[1:] = reduce8(pairs[:, :, None] * nxt[1:, None])
        scores += unary[:, None]
        check(np.isfinite(scores).all(), "invalid draft scores")
        if trace is not None:
            trace.update(result_output=logits, candidates=candidates, transitions=scores)
        tokens = []
        slot = 0
        for ids, row in zip(candidates, scores):
            slot = int(row[slot].argmax())
            tokens.append(int(ids[slot]))
        return tuple(tokens)
