"""Bounded little-endian frames shared by the production service and its supervisor."""

from dataclasses import dataclass
import select
import socket
from struct import Struct
import time

from src.core.gguf import check
from src.hip.chat import END as SWIFT_END
from src.models.glimmer.chat import END, WIDE_CONTEXT
from src.models.nemochonk.chat import EOS as NEMO_EOS

CHECKPOINT_STEPS = (0, 4096, 8192)
CACHE_SLOTS = (1, 2, 3, 4)
SAMPLE_DEPTHS = (4, 5, 6, 7)
LENGTH = Struct("<I")
LP_ENTRY = Struct("<If")
HEADER = Struct("<cIIqffII")
SWIFT_HEADER = Struct("<cIIqffIf")
NEMO_HEADER = Struct("<cIIqffBBHf")
# The opening admission uses seven rows, then up to 31 groups of 14.
SWIFT_FIRST, SWIFT_TILE = 441, 448
NEMO_TILE = 8192
NEMO_DECODE_BATCH = 8
MAX_BODY = HEADER.size + 4 * (WIDE_CONTEXT - 1)
MAX_VISION_BODY = 16 << 20
F32 = Struct("<f")


def _float(value):
    return F32.unpack(F32.pack(value))[0]


@dataclass(frozen=True)
class Prompt:
    ids: tuple[int, ...]
    limit: int
    depth: int
    n_logprobs: int = 0

    @property
    def prompt_tokens(self):
        return len(self.ids)


def encode(request, family="glimmer"):
    row = request.row
    fields = request.prompt_tokens, request.limit, row.get("seed", -1), row.get("temperature", 1), row.get("top_p", .95)
    if family == "swift":
        check(row.get("depth", 6) == 6 and row.get("top_k", 20) == 20, "invalid Swift depth or top_k")
        header = SWIFT_HEADER.pack(b"S", *fields, 6, row.get("presence_penalty", 0))
    elif family == "nemochonk":
        depth = row.get("depth", 0)
        n_lp = row.get("n_logprobs", 0)
        check(depth in (0, 1) and 0 <= n_lp <= 21, "invalid NemoChonk depth or logprobs")
        header = NEMO_HEADER.pack(b"N", *fields, depth, n_lp, row.get("top_k", 64), row.get("min_p", 0.0))
    else:
        check(family == "glimmer", "invalid production family")
        n_lp = row.get("n_logprobs", 0)
        depth = row["depth"]
        check(0 <= n_lp <= 21 and (not n_lp or depth == 0), "invalid Glimmer logprobs or depth")
        header = HEADER.pack(b"R", *fields, depth | (n_lp << 16), row.get("top_k", 20))
    return header + Struct(f"<{request.prompt_tokens}I").pack(*request.ids)


def _unpack(body, max_output, header, expected):
    check(type(max_output) is int and 0 < max_output < WIDE_CONTEXT, "invalid reply ceiling")
    check(header.size <= len(body) <= header.size + 4 * (WIDE_CONTEXT - 1), "invalid request size")
    tag, n, limit, *settings = header.unpack_from(body)
    check(tag == expected and 0 < limit <= max_output and 0 < n <= WIDE_CONTEXT - limit and
          len(body) == header.size + n * 4, "invalid prompt or reply size")
    return n, limit, *settings


def decode(body, max_output):
    n, limit, seed, temperature, p, depth_word, k = _unpack(body, max_output, HEADER, b"R")
    depth, n_lp = depth_word & 0xFFFF, depth_word >> 16
    check(0 <= n_lp <= 21, "invalid Glimmer logprobs count")
    if seed == -1:
        expected_depth = 0 if n_lp else 7
        check((temperature, p, depth, k) == (1, _float(.95), expected_depth, 20), "invalid greedy request")
    else:
        valid_depth = (depth == 0) if n_lp else (depth in SAMPLE_DEPTHS)
        check(0 <= seed < 2**32 - 1 and _float(.01) <= temperature <= 2 and _float(.001) <= p <= 1
              and valid_depth and 1 <= k <= 64, "invalid sampling request")
    ids = Struct(f"<{n}I").unpack_from(body, HEADER.size)
    check(max(ids) < 202048, "invalid token ID")
    return Prompt(ids, limit, depth, n_lp)


def decode_swift(body, max_output):
    n, limit, seed, temperature, p, depth, presence = _unpack(body, max_output, SWIFT_HEADER, b"S")
    check(depth == 6, "invalid Swift depth")
    if seed == -1:
        check((temperature, p, presence) == (1, _float(.95), 0), "invalid greedy request")
    else:
        check(0 <= seed < 2**32 and _float(.01) <= temperature <= 2 and _float(.001) <= p <= 1
              and 0 <= presence <= 2, "invalid sampling request")
    ids = Struct(f"<{n}I").unpack_from(body, SWIFT_HEADER.size)
    check(max(ids) < 248320, "invalid token ID")
    return Prompt(ids, limit, depth)


def decode_nemochonk(body, max_output):
    n, limit, seed, temperature, p, depth, n_lp, k, min_p = _unpack(body, max_output, NEMO_HEADER, b"N")
    check(0 <= n_lp <= 21, "invalid NemoChonk logprobs count")
    if seed == -1:
        check(depth in (0, 1) and (temperature, p, k, min_p) == (1, _float(.95), 64, 0), "invalid greedy request")
    else:
        check(depth in (0, 1) and 0 <= seed < 2**32 - 1 and _float(.01) <= temperature <= 2
              and _float(.001) <= p <= 1 and 1 <= k <= 64 and 0 <= min_p <= 1, "invalid sampling request")
    ids = Struct(f"<{n}I").unpack_from(body, NEMO_HEADER.size)
    check(max(ids) < 262144, "invalid token ID")
    return Prompt(ids, limit, depth, n_lp)


def _transfer(channel, view, writing, deadline, poll):
    ready = select.poll()
    ready.register(channel, select.POLLOUT if writing else select.POLLIN)
    while view:
        if poll:
            poll()
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Glimmer frame deadline")
        if not ready.poll(min(50, left * 1000)):
            continue
        if time.monotonic() >= deadline:
            raise TimeoutError("Glimmer frame deadline")
        try:
            if writing:
                n = channel.send(view, socket.MSG_DONTWAIT)
            else:
                n = channel.recv_into(view, len(view), socket.MSG_DONTWAIT)
        except BlockingIOError:
            continue
        if not n:
            raise EOFError("Glimmer channel closed")
        view = view[n:]


def send_frame(channel, body, deadline, poll=None, *, maximum=MAX_BODY):
    check(0 < len(body) <= maximum <= MAX_VISION_BODY, "invalid outgoing frame size")
    _transfer(channel, memoryview(LENGTH.pack(len(body)) + body), True, deadline, poll)


def recv_frame(channel, deadline, poll=None, *, maximum=MAX_BODY):
    header = bytearray(LENGTH.size)
    _transfer(channel, memoryview(header), False, deadline, poll)
    size, = LENGTH.unpack(header)
    check(0 < size <= maximum <= MAX_VISION_BODY, "invalid incoming frame size")
    body = bytearray(size)
    _transfer(channel, memoryview(body), False, deadline, poll)
    return bytes(body)


BLOCK = Struct("<cIQ")


class Progress:
    """Check one complete native reply per admission before forwarding any draws."""

    vocab = 202048
    stops = END[0], END[2]

    def __init__(self, prompt, previous, checkpoint_step=0, slots=1, inactive=(), floor=0):
        from src.models.glimmer.exchange import cached_tokens

        check(type(checkpoint_step) is int and checkpoint_step in CHECKPOINT_STEPS, "invalid checkpoint step")
        check(type(slots) is int and slots in CACHE_SLOTS and len(inactive) < slots, "invalid conversation slots")
        self.prompt = prompt
        saved = 0
        # All speculative writes must fit in the slack beyond the replayed prompt tile.
        self.cached = cached_tokens(previous, prompt, 128) if previous and previous.limit <= 128 else 0
        if previous:
            # The physical ring snapshot precedes the last 1..128 prompt tokens.
            saved = (previous.prompt_tokens - 1) // 128 * 128
            if self.cached < saved < prompt.prompt_tokens and previous.ids[:saved] == prompt.ids[:saved]:
                self.cached = saved
            elif checkpoint_step:
                bound = min(saved, prompt.prompt_tokens - 1)
                for pos in range(checkpoint_step, bound + 1, checkpoint_step):
                    start = pos - checkpoint_step
                    if previous.ids[start:pos] != prompt.ids[start:pos]:
                        break
                    if pos > floor:
                        self.cached = max(self.cached, pos)
        # Plan the same first-block exchange as native, without changing ownership on cancellation.
        spill = slots > 1 and self.cached < saved
        self.floor = min(floor, self.cached)
        self.inactive = inactive
        for i, ids in enumerate(inactive):
            if self.cached < len(ids) < prompt.prompt_tokens and ids == prompt.ids[:len(ids)]:
                self.cached = self.floor = len(ids)
                self.inactive = inactive[:i] + inactive[i + 1:]
        self.spill_mib = 0
        if spill:
            self.inactive = (previous.ids[:saved],) + self.inactive[:slots - 2]
            self.spill_mib = (139198464 + 13312 * saved + (1 << 20) - 1) >> 20
        self.pos = self.cached
        self.draws = self.prompt_ns = self.decode_ns = 0
        self.done = False

    def _width(self, left):
        from src.models.glimmer.cli import prefill_width

        return prefill_width(left, 128)

    def _decode_width(self):
        return min(self.prompt.depth + 1, self.prompt.limit - self.draws)

    def accept(self, body):
        n_lp = getattr(self.prompt, "n_logprobs", 0)
        stride = 4 + 8 * n_lp
        size = len(body) - BLOCK.size
        check(not self.done and 0 <= size <= 8 * stride and size % stride == 0, "unexpected block size")
        count = size // stride
        tag, width, ns = BLOCK.unpack_from(body)
        ids = tuple(i for i, in LENGTH.iter_unpack(body[BLOCK.size:BLOCK.size + 4 * count]))
        check(0 < ns <= 15_000_000_000 and all(i < self.vocab for i in ids) and
              not any(i in self.stops for i in ids[:-1]), "invalid block timing or draws")
        left = self.prompt.prompt_tokens - self.pos
        if left:
            check(tag == b"P" and width == self._width(left) and len(ids) == int(width == left),
                  "invalid prompt tile")
            self.pos += width
            self.prompt_ns += ns
        else:
            check(tag == b"D" and width == self._decode_width()
                  and 1 <= len(ids) <= width, "invalid verify round")
            self.decode_ns += ns
        self.draws += len(ids)
        self.done = self.draws == self.prompt.limit or bool(ids and ids[-1] in self.stops)
        return ids

    def metrics(self):
        return dict(cached_tokens=self.cached,
                    pp=(self.pos - self.cached) * 1e9 / self.prompt_ns if self.prompt_ns else 0.,
                    tg=(self.draws - 1) * 1e9 / self.decode_ns if self.decode_ns else 0.)


class SwiftProgress(Progress):
    vocab = 248320
    stops = SWIFT_END

    def __init__(self, prompt, previous=None):
        super().__init__(prompt, None)
        if previous and previous.prompt_tokens > SWIFT_FIRST:
            # Only the last boundary before the final prompt draw survives.
            tiles = (previous.prompt_tokens - 1 - SWIFT_FIRST) // SWIFT_TILE
            saved = SWIFT_FIRST + tiles * SWIFT_TILE
            if saved < prompt.prompt_tokens and previous.ids[:saved] == prompt.ids[:saved]:
                self.cached = self.pos = saved

    def _width(self, left):
        return min(left, SWIFT_TILE if self.pos else SWIFT_FIRST)


def _nemo_slot_bytes(tokens, n_checkpoints=0):
    return 31_653_888 * (1 + n_checkpoints) + 10_240 * tokens


def _unpack_slot(item):
    if item and isinstance(item[0], tuple):
        return item[0], item[1]
    return item, ()


def _pack_slot(ids, cps):
    return (ids, cps) if cps else ids


class NemoChonkProgress(Progress):
    vocab = 262144
    stops = (NEMO_EOS,)

    def __init__(self, prompt, previous=None, checkpoint_step=0, slots=1, inactive=(), floor=0, prev_generated=(),
                 cache_ram_gb=0):
        check(type(checkpoint_step) is int and checkpoint_step in CHECKPOINT_STEPS, "invalid checkpoint step")
        check(type(cache_ram_gb) is int and 0 <= cache_ram_gb <= 64, "invalid cache RAM GB")
        check(type(slots) is int and slots in CACHE_SLOTS and (cache_ram_gb > 0 or len(inactive) < slots),
              "invalid conversation slots")
        self.prompt = prompt
        self.cached = 0
        saved = previous.prompt_tokens if previous else 0
        active_cps = ()
        if previous and saved > 0:
            if checkpoint_step:
                active_cps = tuple(p for p in range(checkpoint_step, saved + 1, checkpoint_step) if p > floor)
            if len(prev_generated) > 1:
                gen_pos = saved + len(prev_generated) - 1
                if (gen_pos < prompt.prompt_tokens
                        and previous.ids == prompt.ids[:saved]
                        and prev_generated[:-1] == prompt.ids[saved:gen_pos]):
                    self.cached = gen_pos
            if not self.cached and saved < prompt.prompt_tokens and previous.ids == prompt.ids[:saved]:
                self.cached = saved
            elif not self.cached and checkpoint_step:
                bound = min(saved, prompt.prompt_tokens - 1)
                for pos in range(checkpoint_step, bound + 1, checkpoint_step):
                    start = pos - checkpoint_step
                    if previous.ids[start:pos] != prompt.ids[start:pos]:
                        break
                    if pos > floor:
                        self.cached = max(self.cached, pos)
        ram_budget = cache_ram_gb << 30
        self.floor = min(floor, self.cached)
        self.inactive = inactive
        matched_idx = None
        for i, item in enumerate(inactive):
            ids, cps = _unpack_slot(item)
            if self.cached < len(ids) < prompt.prompt_tokens and ids == prompt.ids[:len(ids)]:
                self.cached = self.floor = len(ids)
                matched_idx = i
            elif cps:
                for cp in cps:
                    if self.cached < cp < prompt.prompt_tokens and ids[:cp] == prompt.ids[:cp]:
                        self.cached = self.floor = cp
                        matched_idx = i
        if matched_idx is not None:
            self.inactive = inactive[:matched_idx] + inactive[matched_idx + 1:]
        spill = saved > 0 and (matched_idx is not None or self.cached < saved) and (
            _nemo_slot_bytes(saved, len(active_cps)) <= ram_budget if ram_budget else slots > 1)
        self.spill_mib = 0
        if spill:
            candidates = (_pack_slot(previous.ids, active_cps),) + self.inactive
            if ram_budget:
                kept, total = [], 0
                for item in candidates:
                    ids, cps = _unpack_slot(item)
                    b = _nemo_slot_bytes(len(ids), len(cps))
                    if total + b > ram_budget:
                        break
                    total += b
                    kept.append(item)
                self.inactive = tuple(kept)
            else:
                self.inactive = candidates[:slots - 1]
            self.spill_mib = (_nemo_slot_bytes(saved, len(active_cps)) + (1 << 20) - 1) >> 20
        self.pos = self.cached
        self.draws = self.prompt_ns = self.decode_ns = 0
        self.done = False

    def _width(self, left):
        return min(left, NEMO_TILE)

    def _decode_width(self):
        return min(NEMO_DECODE_BATCH, self.prompt.limit - self.draws)
