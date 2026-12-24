"""Prepare short Glimmer text requests or render the guarded token stream."""

import argparse
from datetime import date
import json
from pathlib import Path
import sys

from src.core.gguf import check
from src.models.glimmer.chat import BOS, CHAT_CONTEXT, END, GlimmerTokenizer, WIDE_CONTEXT
from src.models.glimmer.layout import draft_layout, target


def prefill_width(remaining, chunk):
    if chunk == 128 and remaining >= 64:
        return 128 if remaining >= 128 else 64
    return 32 if chunk and remaining >= 32 else min(16, remaining)


def prefill_releases(remaining, chunk):
    releases = 0
    while remaining:
        count, remaining = divmod(remaining, prefill_width(remaining, chunk))
        releases += count
    return releases


def request(row, tokenizer, draft=False, *, chat=False, prefill_chunk=None):
    check(prefill_chunk is None or chat and type(prefill_chunk) is int and
          (prefill_chunk == 32 or prefill_chunk == 128 and draft), "invalid Glimmer chat prefill chunk")
    check(isinstance(row, dict), "expected a JSON object")
    fields = row.keys() - {"limit", "seed", "temperature", "top_p", "depth", "top_k"}
    if chat:
        check(fields == {"ids"}, "chat requires prompt IDs")
    if fields == {"text"} and isinstance(row["text"], str):
        ids = [BOS, *tokenizer.encode(row["text"], special=False)]
    elif fields == {"ids"}:
        ids = row["ids"]
    elif "messages" in fields and fields <= {"messages", "effort", "date"}:
        today = None
        if "date" in row:
            check(type(row["date"]) is str, "expected ISO date")
            today = date.fromisoformat(row["date"])
        ids = tokenizer.chat(row["messages"], row.get("effort", "medium"), today)
    else:
        raise ValueError("expected text, ids or messages")
    seed, limit, depth = row.get("seed", -1), row.get("limit", 8), row.get("depth", 0)
    check(type(seed) is int and -1 <= seed < 2**32 - 1, "invalid seed")
    check(type(limit) is int and 1 <= limit <= (128 if chat else 9), "output limit exceeded")
    depths = (4,) if draft and chat else (0, 4, 6) if draft else (0,)
    if prefill_chunk == 128 and seed < 0:
        depths = (4, 7)
    check(type(depth) is int and depth in depths, "invalid draft depth")
    context = WIDE_CONTEXT if prefill_chunk == 128 else CHAT_CONTEXT
    check(isinstance(ids, list) and 1 <= len(ids) <= (context - limit if chat else 192) and
          all(type(i) is int and 0 <= i < 202048 for i in ids), "invalid or oversized prompt")
    check(chat or not draft or len(ids) + limit - 1 <= 64, "draft trial capacity exceeded")
    temp, p = row.get("temperature", 1), row.get("top_p", .95)
    check(seed >= 0 or not {"temperature", "top_p", "top_k"} & row.keys(), "sampling requires a seed")
    check(type(temp) in (int, float) and .01 <= temp <= 2 and
          type(p) in (int, float) and .001 <= p <= 1, "invalid sampling settings")
    k = row.get("top_k", 20)
    check(type(k) is int and k in (20, 64), "unsupported top-k")
    releases = prefill_releases(len(ids), prefill_chunk)
    if chat:
        releases += (limit - 1) // 8
    return " ".join(map(str, (len(ids), limit, seed, temp, p, depth, k, *ids))), releases


def render(lines, tokenizer, output):
    case = index = 0
    stopped = False
    for line in lines:
        if line.startswith("token "):
            _, seq, pos, token = line.split()
            token = int(token)
            check(case < 12 and index < 9 and not stopped and (int(seq), int(pos)) == (case, index),
                  "invalid Glimmer stream position")
            if case and not index:
                output.write(b"\n")
            stopped = token in END
            if not stopped:
                output.write(tokenizer.decode([token]))
            output.flush()
            index += 1
        elif line.startswith("finish "):
            _, seq, count, reason = line.split()
            check(index and (int(seq), int(count)) == (case, index) and
                  reason == ("stop" if stopped else "limit"), "Glimmer finish")
            case, index, stopped = case + 1, 0, False
        elif line.strip() == "Glimmer passed":
            check(case and not index, "unfinished Glimmer response")
            return
    raise ValueError("incomplete Glimmer stream")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--draft", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=Path)
    mode.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.render and args.draft:
        parser.error("use --draft with --prepare")
    layout, meta = target(args.model)
    tokenizer = GlimmerTokenizer(meta)
    if args.render:
        render(sys.stdin, tokenizer, sys.stdout.buffer)
        return
    rows, releases = [], 0
    while line := sys.stdin.buffer.readline(65537):
        check(len(line) <= 65536, "oversized Glimmer request")
        text, chunks = request(json.loads(line), tokenizer, bool(args.draft))
        releases += chunks
        check(releases <= 12, "too many Glimmer releases")
        rows.append(text)
    check(rows, "empty Glimmer batch")
    files = {"layout.txt": layout, "trial.txt": "request\n",
             "requests.txt": f"{len(rows)} {releases}\n" + "\n".join(rows) + "\n"}
    if args.draft:
        files["draft.txt"] = draft_layout(args.draft)
    args.prepare.mkdir(mode=0o700)
    for name, content in files.items():
        (args.prepare / name).write_text(content)


if __name__ == "__main__":
    main()
