"""Independent single-token CPU equations for the reduced DeepSeek V4.1 graph."""

import numpy as np

from src.core.gguf import GGUF, check
from src.models.qwen4.model import (
    avx_exp, cosf, cpu_top_k, dot, expf, log1pf, reduce8, rms, sigmoid, sinf,
)
from src.models.deepseek.layout import (
    BASE, BLOCK_SIZE, BLOCKS, CLAMP, COMP_BASE, CONFIG, CONTEXT, ENGRAM, EPS,
    HEAD, HEADS, INDEX_SOURCES, INDEX_TOP, ITERS, KV_SOURCES, MULT, OFFSETS,
    PAD, RATIOS, ROT, SCALE, SIZES, STREAMS, TOKEN_MAP, TOP, VOCAB, WINDOW, Layout,
)
from src.models.deepseek.packed import Matrix

# llama.cpp pads the raw and compressed caches separately.
PADDED = 256
ATTN_SCALE = 1 / np.sqrt(np.float32(HEAD))


def rotate(x, pos, base):
    theta = np.full(ROT//2, base ** (-2/ROT), "f4")
    theta[0] = pos
    np.multiply.accumulate(theta, out=theta)
    c, s = cosf(theta), sinf(theta)
    y = x.copy()
    a, b = x[..., -ROT::2], x[..., -ROT+1::2]
    y[..., -ROT::2] = a*c - b*s
    y[..., -ROT+1::2] = b*c + a*s
    return y


def hyper(x, w, op):
    def normalize(p):
        total = EPS + p[0]
        for row in p[1:]:
            total += row
        p *= 1/total

    key = "hc_" + op
    mixes = dot(w(key+"_fn"), rms(x.ravel(), 1, EPS))
    scale = np.repeat(w(key+"_scale"), [STREAMS, STREAMS, STREAMS**2])
    pre, post, comb = np.split(mixes*scale + w(key+"_base"), [STREAMS, 2*STREAMS])
    comb = comb.reshape(STREAMS, STREAMS)
    p = expf(comb - comb.max(axis=1, keepdims=True))
    p *= 1/p.sum(axis=1, keepdims=True)
    p += EPS
    normalize(p)
    for _ in range(ITERS-1):
        normalize(p.T)
        normalize(p)
    return sigmoid(pre)+EPS, 2*sigmoid(post), p


def attend(q, keys, positions, sinks, size):
    # Preserve masked lanes for the CPU's reduction and fused dot product order.
    cache = np.zeros((size, HEAD), "f4")
    cache[positions] = keys
    rows = []
    for head, sink in zip(q, sinks):
        scores = dot(keys, head)*ATTN_SCALE
        peak = max(scores.max(), sink)
        weights = np.zeros(size, "f4")
        weights[positions] = avx_exp(scores-peak)
        total = reduce8(weights.reshape(-1, 8)).sum(dtype="f8") + expf(sink-peak)
        weights *= np.float32(1/total)
        rows.append(dot(cache.T, weights))
    return np.stack(rows)


def experts(x, w, bias, trace, i):
    logits = dot(w("ffn_gate_inp"), x)
    probs = logits.copy()
    small = logits <= 20
    probs[small] = log1pf(expf(logits[small]))
    probs = np.sqrt(probs)
    ids = np.argsort(-(probs+bias), kind="stable")[:TOP]
    weights = probs[ids]
    weights = weights / (np.float32(weights.sum(dtype="f8")) + 1e-20) * SCALE
    trace[f"ffn_moe_topk-{i}"] = ids
    trace[f"ffn_moe_weights_scaled-{i}"] = weights

    def project(group, index):
        def apply(op, value):
            matrix = w("ffn_"+op+"_"+group)
            if isinstance(matrix, Matrix):
                return matrix.project(index, value)
            return dot(matrix[index], value)

        gate = np.minimum(apply("gate", x), CLAMP)
        up = np.clip(apply("up", x), -CLAMP, CLAMP)
        return apply("down", gate / (1+expf(-gate)) * up)

    result = np.zeros_like(x)
    for expert, weight in zip(ids, weights):
        result += weight * project("exps", expert)
    return result + project("shexp", ...)


def compress(x, w, state, i, pos):
    ratio = RATIOS[i]
    latent = dot(w("attn_compressor_kv"), x)
    if ratio == 2:
        gate = dot(w("attn_compressor_gate"), x)
        if pos % 2 == 0:
            state["latent"][:] = latent
            state["gate"][:] = gate
            return
        scores = np.stack((state["gate"], gate))
        p = expf(scores-scores.max(axis=0))
        p *= (1/p.sum(axis=0, dtype="f8")).astype("f4")
        latent = state["latent"]*p[0] + latent*p[1]
    comp = rms(latent, w("attn_compressor_norm"), EPS)
    index = rms(dot(w("indexer.attn_k"), comp), w("indexer.k_norm"), EPS)
    state[f"cache-{i}"][:, pos//ratio] = rotate(np.stack((comp, index)), pos+1-ratio, COMP_BASE)


def select(x, qr, w, index, pos, i, blocks, trace):
    iq = rotate(dot(w("indexer.attn_q_b"), qr).reshape(HEADS, HEAD), pos, COMP_BASE)
    iw = dot(w("indexer.proj"), x) * (1/np.sqrt(np.float32(HEAD*HEADS)))
    dots = np.stack([dot(index, head) for head in iq], axis=1)
    scores = np.full(PADDED, -np.inf, "f4")
    scores[:len(index)] = (np.maximum(dots, 0)*iw).sum(axis=1)
    if i == CONFIG["attention.indexer.candidate_source_layer"]:
        maxima = scores.reshape(-1, BLOCK_SIZE).max(axis=1)
        maxima[(len(index)-1)//BLOCK_SIZE] += 1e30
        blocks = cpu_top_k(maxima, BLOCKS)
    elif blocks is not None:
        trace[f"blocks-{i}"] = np.sort(blocks)
        scores[~np.isin(np.arange(PADDED)//BLOCK_SIZE, blocks)] = -np.inf
    chosen = np.array(cpu_top_k(scores, INDEX_TOP))
    trace[f"idx_top_k-{i}"] = chosen
    return np.sort(chosen[chosen < len(index)]), blocks


def attention(cur, w, state, i, pos, selected, blocks, trace):
    ratio = RATIOS[i]
    base = COMP_BASE if ratio else BASE
    qr = rms(dot(w("attn_q_a"), cur), w("attn_q_a_norm"), EPS)
    q = rotate(dot(w("attn_q_b"), qr).reshape(HEADS, HEAD), pos, base)
    kv = rms(dot(w("attn_kv"), cur), w("attn_kv_a_norm"), EPS)
    state["raw"][i, pos] = rotate(kv, pos, base)
    positions = np.arange(max(0, pos+1-WINDOW), pos+1)
    keys = state["raw"][i, positions]
    if ratio:
        if i in KV_SOURCES:
            compress(cur, w, state, i, pos)
        source = max(layer for layer in KV_SOURCES if layer <= i)
        cache, index = state[f"cache-{source}"]
        if i in INDEX_SOURCES:
            selected, blocks = select(cur, qr, w, index[:(pos+1)//ratio],
                                      pos, i, blocks, trace)
        positions = np.concatenate((positions, PADDED+selected))
        keys = np.vstack((keys, cache[selected]))
        trace[f"selected-{i}"] = positions
    raw = attend(q, keys, positions, w("attn_sinks"), PADDED*(2 if ratio else 1))
    y = rotate(raw, -pos, base)
    trace[f"attn_derope-{i}"] = y
    grouped = np.stack([dot(a, b) for a, b in zip(w("attn_output_a"), y)])
    return dot(w("attn_output_b"), grouped.ravel()), selected, blocks


class Model:
    def __init__(self, path):
        file = GGUF(path)
        self.meta = file.meta
        self.layout = Layout()
        self.w = self.layout.load(file)

    def buffers(self):
        state = {"raw": np.zeros((len(RATIOS), CONTEXT, HEAD), "f4"),
                 "latent": np.zeros(HEAD, "f4"), "gate": np.zeros(HEAD, "f4")}
        for i in KV_SOURCES:
            state[f"cache-{i}"] = np.zeros((2, CONTEXT//RATIOS[i], HEAD), "f4")
        return state

    def _engram(self, x, token, past, w, trace):
        mixed = TOKEN_MAP[token]*MULT[0]
        rows = []
        for n, multiplier in enumerate(MULT[1:], 1):
            mixed ^= TOKEN_MAP[past[-n] if len(past) >= n else PAD]*multiplier
            for _ in range(CONFIG["ple.heads_per_ngram"]):
                j = len(rows)
                rows.append(OFFSETS[j]+mixed % SIZES[j])
        emb = self.w["per_layer_token_embd.weight"][rows].ravel()
        kv = dot(w("engram_kv"), emb)
        width = x.shape[1]
        k = kv[:-width].reshape(x.shape)
        prod = rms(x, 1, EPS)*rms(k, 1, EPS)*w("engram_gate")
        score = prod.sum(axis=1, keepdims=True, dtype="f8").astype("f4")*(1/np.sqrt(np.float32(width)))
        gate = sigmoid(np.where(score < 0, -1, 1).astype("f4") * np.sqrt(np.maximum(abs(score), EPS)))
        trace[f"engram_gate-{ENGRAM}"] = gate
        return x + gate*kv[-width:]

    @np.errstate(over="raise", invalid="raise", divide="raise")
    def step(self, token, past, state, *, features=None):
        pos = len(past)
        check(features is None, "unsupported draft features")
        check(type(token) is int and 0 <= token < VOCAB, "invalid token")
        check(pos < CONTEXT, "context exhausted")
        x = np.tile(self.w["token_embd.weight"][token], (STREAMS, 1))
        trace = {}
        prev = blocks = selected = None
        for i in range(len(RATIOS)):
            prefix = f"blk.{i}."

            def w(key):
                return self.w[prefix+key+".weight"]

            if i == ENGRAM:
                x = self._engram(x, token, past, w, trace)
                trace[f"engram_out-{i}"] = x

            for op in ("attn", "ffn"):
                # Pre-mix weights take effect one sublayer later.
                cur = x[0] if prev is None else (x*prev[:, None]).sum(axis=0)
                prev, post, comb = hyper(x, w, op)
                trace[f"hc_{op}_pre-{i}"] = cur
                cur = rms(cur, w(op+"_norm"), EPS)
                if op == "attn":
                    y, selected, blocks = attention(cur, w, state, i, pos, selected, blocks, trace)
                else:
                    y = experts(cur, w, self.w[prefix+"exp_probs_b.bias"], trace, i)
                trace[f"{op}_out-{i}"] = y
                residual = x
                x = post[:, None]*y
                for row, mix in zip(residual, comb):
                    x += mix[:, None]*row
            trace[f"l_out-{i}"] = x
        z = (x*prev[:, None]).sum(axis=0)
        trace["hc_out"] = z
        trace["logits"] = dot(self.w["output.weight"], rms(z, self.w["output_norm.weight"], EPS))
        check(all(np.isfinite(v).all() for v in trace.values()), "nonfinite output")
        return trace
