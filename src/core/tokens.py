"""Qwen byte BPE and the two pinned CPU sampling modes for tiny fixtures."""

from collections import OrderedDict
import re
import unicodedata

import numpy as np

from src.core.gguf import check
from src.models.qwen4.model import softmax


# Collapse Unicode categories to single ASCII representatives at matching positions.
# Keep apostrophes, ASCII letters and line breaks for contractions and whitespace.
PIECES = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\na-zA-Z0-9]?[a-zA-Z]+|"
                    r"[0-9]| ?[^\sa-zA-Z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", re.ASCII)


def category(c, marks):
    if c.isascii():
        return c
    if marks and unicodedata.category(c)[0] == "M":
        return "X"
    return {"L": "X", "N": "0"}.get(unicodedata.category(c)[0], "\t" if c.isspace() else "!")


class Tokenizer:
    max_bytes = 4096

    def __init__(self, meta):
        p = {k.removeprefix("tokenizer.ggml."): v for k, v in meta.items()
             if k.startswith("tokenizer.ggml.")}
        check(p["model"] == "gpt2" and p["pre"] in ("qwen2", "qwen35", "qwen4")
              and not p.get("add_bos_token") and not p.get("add_eos_token"),
              "expected Qwen byte BPE without automatic markers")
        self.marks = p["pre"] != "qwen2"
        self.whole = p["pre"] == "qwen4"
        self._vocabulary(p)

    def _vocabulary(self, p):
        self.ids = {piece: i for i, piece in enumerate(p["tokens"])}
        types = p["token_type"]
        check(len(self.ids) == len(p["tokens"]) == len(types) and set(types) <= {1, 3, 4, 5}
              and "" not in self.ids, "invalid vocabulary")
        self.unused = {piece for piece, i in self.ids.items() if types[i] == 5}
        self.eos = p["eos_token_id"]
        self.special = {piece for piece, i in self.ids.items() if types[i] in (3, 4)}
        check(type(self.eos) is int and 0 <= self.eos < len(types) and types[self.eos] == 3,
              "missing EOS marker")
        self.pattern = re.compile("(" + "|".join(map(re.escape, sorted(self.special, key=len,
                                                                      reverse=True))) + ")")
        self.ranks = {tuple(m.split(" ")): i for i, m in enumerate(p["merges"])}
        check(len(self.ranks) == len(p["merges"]) and
              all(len(pair) == 2 and all(s in self.ids and s not in self.special and s not in self.unused
                                         for s in (*pair, "".join(pair)))
                  for pair in self.ranks), "invalid merge table")
        printable = {*range(33, 127), *range(161, 173), *range(174, 256)}
        extra = iter(range(256, 512))
        self.alphabet = [chr(i if i in printable else next(extra)) for i in range(256)]
        check(set(self.alphabet) <= self.ids.keys() - self.special - self.unused, "incomplete byte vocabulary")
        byte = {c: i for i, c in enumerate(self.alphabet)}
        self.pieces = [s.encode() if s in self.special or s in self.unused else bytes(byte[c] for c in s)
                       for s in p["tokens"]]
        self._piece_cache = {}
        self._encode_cache = OrderedDict()

    def _matches(self, part):
        if part.isascii():
            return PIECES.finditer(part)
        return PIECES.finditer("".join(category(c, self.marks) for c in part))

    def encode(self, text, *, special=True):
        check(len(text.encode()) <= self.max_bytes, "prompt exceeds tiny tokenizer limit")
        cache = getattr(self, "_encode_cache", None)
        key = (special, text)
        if cache is not None and key in cache:
            cache.move_to_end(key)
            return list(cache[key])
        piece_cache = getattr(self, "_piece_cache", None)
        ids = []
        for part in (self.pattern.split(text) if special else [text]):
            if special and part in self.special:
                ids.append(self.ids[part])
                continue
            for match in self._matches(part):
                tok_str = part[match.start():match.end()]
                if piece_cache is not None and (cached_ids := piece_cache.get(tok_str)) is not None:
                    ids.extend(cached_ids)
                    continue
                span = tok_str.encode()
                # The ranked merge loop can take quadratic time in one span.
                check(len(span) <= 4096, "tokenizer span too long")
                symbols = [self.alphabet[b] for b in span]
                if self.whole and (piece := "".join(symbols)) in self.ids and (
                        piece not in self.special and piece not in self.unused):
                    res = (self.ids[piece],)
                else:
                    while len(symbols) > 1:
                        rank, i = min((self.ranks.get(pair, len(self.ranks)), j)
                                      for j, pair in enumerate(zip(symbols, symbols[1:])))
                        if rank == len(self.ranks):
                            break
                        symbols[i:i+2] = [symbols[i] + symbols[i+1]]
                    res = tuple(self.ids[s] for s in symbols)
                if piece_cache is not None:
                    if len(piece_cache) >= 65536:
                        piece_cache.clear()
                    piece_cache[tok_str] = res
                ids.extend(res)
        if cache is not None and len(text) <= 262144:
            cache[key] = tuple(ids)
            if len(cache) > 1024:
                cache.popitem(last=False)
        return ids

    def decode(self, ids):
        check(all(type(i) is int and 0 <= i < len(self.pieces) for i in ids), "invalid token")
        return b"".join(self.pieces[i] for i in ids)


def sample(logits, rng):
    if rng is None:
        return int(logits.argmax())
    ids = np.argsort(-logits, kind="stable")[:20]
    cdf = np.cumsum(softmax(logits[ids]))
    ids = ids[:int(np.searchsorted(cdf, 0.95)) + 1]
    probs = np.exp(logits[ids] - logits[ids[0]]).cumsum(dtype="f8")
    # Match libstdc++ generate_canonical<double> on two MT19937 words, low word first.
    low, high = rng.randint(2**32, size=2, dtype="uint32").tolist()
    draw = (low + (high << 32)) / 2**64
    return int(ids[np.searchsorted(probs, draw*probs[-1])])
