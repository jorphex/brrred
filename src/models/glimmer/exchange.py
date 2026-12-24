"""Validate Glimmer resident request bytes and each completed native release."""

from contextlib import contextmanager
import fcntl
from io import BytesIO
import os
import re

from src.core.gguf import check
from src.models.glimmer.chat import CHAT_BYTES, END, WIDE_BYTES
from src.models.glimmer.cli import prefill_releases, prefill_width, request

MIRROR_TRIAL = b"resident32-cache-mirror-v1\n"
THREE_TRIAL = b"resident32-cache-three-v1\n"
WIDE_TRIAL = b"resident128-cache-v1\n"


@contextmanager
def admission(root):
    # A command must reach the socket before the supervisor can decide to retire.
    fd = os.open(root, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def cached_tokens(previous, current, chunk):
    if previous is None:
        return 0
    pos = 0
    while True:
        old, new = previous.prompt_tokens - pos, current.prompt_tokens - pos
        width = prefill_width(old, chunk)
        if old <= width or new <= width or prefill_width(new, chunk) != width:
            break
        end = pos + width
        if previous.ids[pos:end] != current.ids[pos:end]:
            break
        pos = end
    # Match reusable_prompt. After wrap retain a full window before the replayed tile.
    retained = 128 if chunk == 128 else 32
    if previous.prompt_tokens > 2048 and (current.prompt_tokens < previous.prompt_tokens or old > retained):
        return 0
    return pos


def _number(field):
    return int(field) if field.isdigit() else float(field)


class Exchange:
    """One request. The supervisor checks prefix at ready and idle after the last done."""

    def __init__(self, wire: bytes, trial: bytes, draft: bool, seq: int, previous=None, *, checkpoint=None):
        self.triple = trial == THREE_TRIAL
        self.mirror = self.triple or trial == MIRROR_TRIAL
        # Only the two-card mirror shares its trial across both request widths.
        wide = trial == WIDE_TRIAL or (trial == MIRROR_TRIAL and wire.startswith(b"chat128-v1 "))
        check(((self.mirror or wide) and draft) or trial in (
            b"resident\n", b"resident-cache-v1\n", b"resident32-v1\n", b"resident32-cache-v1\n"
        ), "invalid Glimmer profile")
        self.seq, self.trial = seq, trial
        self.paired = not wide and trial.startswith(b"resident32")
        self.chunk = 128 if wide else 32 if self.paired else None
        check((seq == 0 and previous is None) or
              (previous is not None and previous.finished and previous.seq + 1 == seq and
               previous.trial == trial and previous.chunk == self.chunk and bool(previous.depth) == draft),
              "invalid Glimmer request sequence")
        check(len(wire) <= (WIDE_BYTES if wide else CHAT_BYTES), "oversized Glimmer request")
        _, limit, seed, temp, p, depth, k, *ids = wire.partition(b"\n")[2].split()
        self.limit, self.ids = int(limit), list(map(int, ids))
        del ids
        # Give the sensor thread a full sweep between the two large GIL-bound conversions.
        if checkpoint is not None and len(wire) > CHAT_BYTES:
            checkpoint()
        self.prompt_tokens = len(self.ids)
        row = dict(limit=self.limit, ids=self.ids, seed=int(seed), depth=int(depth))
        if row["seed"] >= 0:
            row.update(temperature=_number(temp), top_p=_number(p), top_k=int(k))
        # Round-trip checks both counts, greedy defaults and the exact API wire syntax.
        text, releases = request(row, None, draft=draft, chat=True, prefill_chunk=self.chunk)
        profile = f"chat{self.chunk}-v1 ".encode() if self.chunk else b""
        check(wire == profile + f"1 {releases}\n{text}\n".encode(), "invalid Glimmer request")

        self.depth = row["depth"]
        self.cached = cached_tokens(previous, self, self.chunk) if b"-cache-" in trial else None
        self.prefix = b"" if self.cached is None else f"Glimmer cached {seq} {self.cached}\n".encode()
        self.idle = f"Glimmer idle {seq}\n".encode()
        self.gates = releases - prefill_releases(self.cached or 0, self.chunk)
        # Each peer needs one priming permit outside the wire count.
        if self.mirror and self.cached == 0 and self.prompt_tokens >= 2048:
            self.gates += 2 if self.triple else 1
        self.prefill = self.gates - (self.limit - 1) // 8
        self.index = 0
        self.finished = False

    def accept(self, delta: bytes) -> bool:
        """Consume exactly the output of one permit, excluding the idle line."""
        check(not self.finished, "release after Glimmer finish")
        stream = BytesIO(delta)
        # Only the final prompt block emits draws. Subsequent gates each start at a multiple of eight.
        emitted = (self.index + 1 - self.prefill) * 8
        stopped = False
        if emitted >= 0:
            end = min(self.limit, emitted + 8)
            while emitted < end and not stopped:
                start = emitted
                width = min(self.depth + 1, end - start) if start else 1
                line = stream.readline()
                for i in range(start, start + width):
                    match = re.fullmatch(f"token 0 {i} (0|[1-9][0-9]{{0,5}})\n".encode(), line)
                    check(match and int(match[1]) < 202048, "invalid Glimmer draw")
                    emitted += 1
                    stopped = int(match[1]) in (END[0], END[2])
                    line = stream.readline()
                    if stopped or line.startswith(b"step "):
                        break
                event = (f"step 0 {self.prompt_tokens+start-1} {width} {emitted-start}" if start else
                         f"prefill 0 {self.prompt_tokens}")
                timing = re.fullmatch(event.encode() + rb" (0|[1-9][0-9]{0,18})\n", line)
                check(timing and int(timing[1]) < 2**63, "invalid Glimmer timing record")
        done = stopped or emitted == self.limit
        if done:
            reason = "stop" if stopped else "limit"
            check(stream.readline() == f"finish 0 {emitted} {reason}\n".encode(), "invalid Glimmer finish")
        check(not stream.read(1), "trailing Glimmer release output")
        self.index += 1
        self.finished = done
        return done
