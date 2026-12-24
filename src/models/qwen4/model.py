"""Single-position, FP32 equations for the small qwen4exp CPU reference."""

import ctypes
from dataclasses import dataclass, field
import heapq

import numpy as np

from src.core.gguf import GGUF, check
from src.core.q8 import Projection
from src.models.qwen4.layout import Layout


@dataclass(order=True)
class Candidate:
    # The pinned CPU partial_sort compares only scores, including ties at zero.
    score: float
    index: int = field(compare=False)


def cpu_top_k(scores, limit):
    heap = [Candidate(scores[i], i) for i in range(limit)]
    heapq.heapify(heap)
    for i in range(limit, len(scores)):
        if scores[i] > heap[0].score:
            heapq.heapreplace(heap, Candidate(scores[i], i))
    ids = [heapq.heappop(heap).index for _ in range(limit)][::-1]
    # The pinned CPU ggml_top_k swaps the first pair to advertise unordered output.
    if limit > 1:
        ids[0], ids[1] = ids[1], ids[0]
    return ids


def _scalar_math(name):
    # Use the same scalar libm rounding as GGML. Rounding a double result to
    # float instead can change a recurrent state on the next token.
    func = getattr(ctypes.CDLL(None), name)
    func.argtypes = [ctypes.c_float]
    func.restype = ctypes.c_float
    return np.vectorize(func, otypes=["f"])


expf = _scalar_math("expf")
log1pf = _scalar_math("log1pf")
cosf = _scalar_math("cosf")
sinf = _scalar_math("sinf")


def dot(weight, x):
    """Single-row projection or per-head state product on the pinned CPU."""
    if isinstance(weight, Projection):
        return weight @ x
    # Four AVX2 accumulators with fused products, followed by a scalar tail
    # with separate multiply and add rounding (including low-rank HC rows).
    end = x.shape[-1] // 32 * 32
    acc = np.zeros(weight.shape[:-1] + (32,), "f4")
    for j in range(0, end, 32):
        acc[:] = weight[..., j:j+32] * x[..., j:j+32].astype("f8") + acc
    for n in (16, 8, 4):
        acc[..., :n] += acc[..., n:2*n]
    y = (acc[..., 0]+acc[..., 1]) + (acc[..., 2]+acc[..., 3])
    for j in range(end, x.shape[-1]):
        y += weight[..., j] * x[..., j]
    return y


def sigmoid(x):
    with np.errstate(over="ignore"):
        return 1 / (1 + expf(-x))


def silu(x):
    return x / (1 + avx_exp(-x))


def avx_exp(x):
    # Match GGML's AVX2 exponential rounding before the next Q8 projection.
    def fma(a, b, c):
        return (np.float64(a)*b + c).astype("f4")

    h = float.fromhex
    x = np.clip(x, -100, 100)
    n = fma(x, h("0x1.715476p0"), 12582912) - 12582912
    b = fma(-n, h("0x1.7f7d1cp-20"), fma(-n, h("0x1.62e4p-1"), x))
    u = b*b
    hi = fma(b, h("0x1.0e4020p-7"), h("0x1.573e2ep-5"))
    mid = fma(b, h("0x1.555e66p-3"), h("0x1.fffdb6p-2"))
    lo = b * h("0x1.ffffecp-1")
    with np.errstate(over="ignore"):
        return np.ldexp(1 + fma(u, fma(u, hi, mid), lo), n.astype("i4"))


def swiglu(gate, up):
    return silu(gate)*up


def rms(x, gamma, eps):
    mean = (x*x).mean(axis=-1, keepdims=True, dtype="f8").astype("f4")
    return x * (1 / np.sqrt(mean + eps)) * gamma


def reduce8(x):
    y = x[..., :4]+x[..., 4:]
    return (y[..., 0]+y[..., 2]) + (y[..., 1]+y[..., 3])


def normalize_attention(weights):
    # GGML sums each eight-cell group in FP32 and accumulates the groups in double.
    total = reduce8(weights.reshape(len(weights), -1, 8)).sum(axis=1, dtype="f8")
    weights *= (1/total).astype("f4")[:, None]


def softmax(x):
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def rotary(x, pos, base):
    # All text coordinates agree. The two halves form the complex pairs.
    a, b = np.split(x, 2, axis=-1)
    # GGML advances the angle in FP32. Independent powers drift at long prefixes.
    theta = np.full(a.shape[-1], base ** (-1 / a.shape[-1]), dtype="f4")
    theta[0] = pos
    np.multiply.accumulate(theta, out=theta)
    c, s = cosf(theta), sinf(theta)
    return np.concatenate((a*c - b*s, b*c + a*s), axis=-1)


def convolve(x, history, kernel, dilation=1):
    taps = np.vstack((history[::dilation], x))
    if history.size:
        history[:-1] = history[1:]
        history[-1] = x
    return silu((taps.T * kernel).sum(axis=1))


class Model:
    def __init__(self, path):
        file = GGUF(path)
        self.meta = file.meta
        self.layout = Layout(file.meta)
        self.w = self.layout.load(file)
        self.weight_bytes = sum(t.nbytes for t in self.w.values())

    def buffers(self):
        return {k: np.zeros(shape, "f4") for k, shape in self.layout.buffers.items()}

    def _mix(self, x, prefix):
        h = self.layout.streams
        z = rms(x, self.w[prefix + "_norm.weight"], self.layout.eps)
        low = silu(dot(self.w[prefix + "_down.weight"], z.ravel()) / h)
        gates = sigmoid(dot(self.w[prefix + "_up.weight"], low)).reshape(z.shape)
        inject = self.w.get(prefix + "_inject.weight")
        gain = None if inject is None else 2 * sigmoid(dot(inject, z.ravel()) / h)[:, None]
        return (z*gates).mean(axis=0), gain

    def _ple(self, x, w, token, past, history, trace):
        cfg = self.layout
        p = cfg.params
        eos = p["ple.eos_token_id"]
        multipliers = p["ple.layer_multipliers"]
        mixed = token * multipliers[0]
        rows = []
        previous = iter(reversed(past))
        for n in range(1, cfg.ngram):
            t = next(previous, eos)
            if t == eos:
                previous = iter(())
            mixed = (mixed ^ (t*multipliers[n])) & ((1 << 64)-1)
            for _ in range(cfg.per_gram):
                i = len(rows)
                rows.append(p["ple.head_offsets"][i] + mixed % p["ple.head_vocab_sizes"][i])
        emb = self.w["per_layer_token_embd.weight"][rows].ravel()
        emb *= self.w.get("per_layer_token_embd.scale", 1)
        k = rms(dot(w("ple_key"), emb).reshape(x.shape), w("ple_norm_key"), cfg.eps)
        q = rms(x, w("ple_norm_query"), cfg.eps)
        score = (k*q).sum(axis=1, keepdims=True, dtype="f8").astype("f4")
        score *= 1 / np.sqrt(np.float32(cfg.width))
        gate = sigmoid(np.sign(score) * np.sqrt(np.maximum(abs(score), 1e-6)))
        gated = gate * dot(w("ple_value"), emb)
        z = rms(gated, w("ple_norm_conv"), cfg.eps)
        conv = convolve(z.ravel(), history, w("ple_conv1d")[:, 0], cfg.ngram)
        trace[f"ple_gate-{cfg.ple}"] = gate
        trace[f"ple_conv_out-{cfg.ple}"] = conv
        return x + (gated + conv.reshape(x.shape))

    def _linear(self, x, w, prefix, state, trace, i):
        c = self.layout
        z = convolve(dot(w("attn_qkv"), x), state[prefix + "conv"], w("ssm_conv1d"))
        q, k, v = np.split(z.reshape(-1, c.state), [c.groups, 2*c.groups])
        heads = np.arange(c.vheads) % c.groups
        scale = 1 / np.sqrt(np.float32(c.state))
        q, k = [rms(a, scale, c.eps/c.state)[heads] for a in (q, k)]
        dt = dot(w("ssm_alpha"), x) + self.w[prefix + "ssm_dt.bias"]
        # The CPU softplus returns its input directly above 20.
        small = dt <= 20
        dt[small] = log1pf(expf(dt[small]))
        beta = sigmoid(dot(w("ssm_beta"), x))
        memory = state[prefix + "delta"]
        memory *= expf(self.w[prefix + "ssm_a"] * dt)[:, None, None]
        error = (v - dot(memory, k[:, None, :])) * beta[:, None]
        memory[:] = memory + error[:, :, None].astype("f8") * k[:, None, :]
        y = dot(memory, q[:, None, :]) * scale
        out = rms(y, w("ssm_norm"), c.eps).ravel() * sigmoid(dot(w("attn_gate"), x))
        trace[f"final_output-{i}"] = out
        return dot(w("ssm_out"), out)

    def _select(self, x, w, pools, pos, ratio):
        c = self.layout
        # The unfinished row holds a raw sum. Only complete rows are scored.
        row = pools[pos // ratio]
        row += dot(w("indexer.k_proj"), x)
        count, tail = divmod(pos+1, ratio)
        if not tail:
            key = rms(row * np.float32(1/ratio), w("indexer.k_norm"), c.eps)
            row[:] = rotary(key, pos+1-ratio, c.base)
        limit = c.index_top // ratio
        if count <= limit:
            return np.arange(pos+1)
        q = dot(w("indexer.q_proj"), x).reshape(-1, c.head)
        q = rotary(rms(q, w("indexer.q_norm"), c.eps), pos, c.base)
        scores = (np.maximum(pools[:count] @ q.T, 0) / np.sqrt(np.float32(c.head))).sum(axis=1)
        check(np.isfinite(scores).all(), "invalid index scores")
        chosen = np.sort(cpu_top_k(scores, limit))
        members = chosen[:, None]*ratio + np.arange(ratio)
        return np.append(members, np.arange(count*ratio, pos+1))

    def _attention(self, x, w, cache, pos, selected):
        c = self.layout
        q, gate = dot(w("attn_q"), x).reshape(c.heads, 2, c.head).transpose(1, 0, 2)
        q = rotary(rms(q, w("attn_q_norm"), c.eps), pos, c.base)
        k = dot(w("attn_k"), x).reshape(c.kv, c.head)
        cache[0, pos] = rotary(rms(k, w("attn_k_norm"), c.eps), pos, c.base)
        cache[1, pos] = dot(w("attn_v"), x).reshape(c.kv, c.head)
        group = np.arange(c.heads) // (c.heads // c.kv)
        keys = cache[0, selected][:, group]
        scale = c.params.get("attention.scale") or 1 / np.sqrt(np.float32(c.head))
        scores = dot(keys, q).T * scale
        # Masked positions still determine the AVX lanes of later keys and values.
        width = (pos//32 + 1)*32
        weights = np.zeros((c.heads, width), "f4")
        weights[:, selected] = avx_exp(scores - scores.max(axis=1, keepdims=True))
        normalize_attention(weights)
        values = np.zeros((c.kv, c.head, width), "f4")
        values[:, :, :pos+1] = cache[1, :pos+1].transpose(1, 2, 0)
        y = np.stack([dot(values[g], row) for g, row in zip(group, weights)])
        return dot(w("attn_output"), (y * sigmoid(gate)).ravel())

    def _experts(self, x, w, trace, i):
        # The router normalizes all experts before gathering and renormalizing.
        scores = dot(w("ffn_gate_inp"), x)
        probs = expf(scores - scores.max())
        probs *= np.float32(1 / probs.sum(dtype="f8"))
        ids = np.argsort(-probs, kind="stable")[:self.layout.top]
        trace[f"ffn_moe_topk-{i}"] = ids
        mixture = probs[ids]
        mixture /= np.float32(mixture.sum(dtype="f8"))
        mixture *= self.layout.params.get("expert_weights_scale") or 1
        y = np.zeros_like(x)
        for expert, weight in zip(ids, mixture):
            gate, up = np.split(dot(w("ffn_gate_up_exps")[expert], x), 2)
            y += weight * dot(w("ffn_down_exps")[expert], swiglu(gate, up))
        shared = swiglu(dot(w("ffn_gate_shexp"), x), dot(w("ffn_up_shexp"), x))
        return y + sigmoid(dot(w("ffn_gate_inp_shexp"), x)) * dot(w("ffn_down_shexp"), shared)

    @np.errstate(over="raise", invalid="raise", divide="raise")
    def step(self, token, past, state, *, features=None):
        """Consume one ID in the caller's private working buffers."""
        c = self.layout
        check(type(token) is int and 0 <= token < c.vocab, "invalid token")
        check(len(past) < c.context, "context exhausted")
        x = np.tile(self.w["token_embd.weight"][token], (c.streams, 1))
        trace = {}
        for i, recurrent in enumerate(c.recurrent):
            prefix = f"blk.{i}."

            def w(key):
                return self.w[prefix + key + ".weight"]

            if i == c.ple:
                x = self._ple(x, w, token, past, state["ple"], trace)
            z, gain = self._mix(x, prefix + "hc_attn")
            if features is not None:
                features[i] = z
            if recurrent:
                y = self._linear(z, w, prefix, state, trace, i)
            else:
                selected = slice(len(past)+1)
                if ratio := c.ratios[i]:
                    selected = self._select(z, w, state[prefix + "pools"], len(past), ratio)
                    trace[f"selected-{i}"] = selected
                y = self._attention(z, w, state[prefix + "kv"], len(past), selected)
                trace[f"attn_output-{i}"] = y
            x += gain*y
            z, gain = self._mix(x, prefix + "hc_ffn")
            y = self._experts(z, w, trace, i)
            trace[f"ffn_out-{i}"] = y
            x += gain*y
        z, _ = self._mix(x, "output_hc")
        trace["logits"] = dot(self.w["output.weight"], z)
        check(all(np.isfinite(a).all() for a in trace.values()), "nonfinite output")
        return trace
