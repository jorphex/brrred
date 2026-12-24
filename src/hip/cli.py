"""Prepare bounded Swift requests or stream the guarded decoder's token records."""

import argparse
import io
import json
from pathlib import Path
import struct
import sys

from src.core.gguf import check, read_shards
from src.hip.chat import END, SwiftTokenizer
from src.hip.dflash import write_draft_index
from src.hip.swift import write_index


PRESETS = {"thinking": (1, .95, 0), "non-thinking": (.7, .8, 1.5)}


CONTEXTS = (96, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
PREFILL_CHUNKS = (*range(1, 8), 14, 28)


def request(row, tokenizer, *, speculative=False, context=None, prefill_chunk=None):
    check(context is None or type(context) is int and context in CONTEXTS, "invalid Swift context")
    if prefill_chunk is not None:
        check(context is not None and type(prefill_chunk) is int and prefill_chunk in PREFILL_CHUNKS,
              "invalid Swift prefill chunk")
        check(prefill_chunk != 28 or context == 4096, "Swift prefill width 28 requires context 4096")
    check(context not in (8192, 16384, 32768) or prefill_chunk == 14, "Swift context above 4096 requires prefill width 14")
    capacity = context or 96
    check(isinstance(row, dict), "expected a request object")
    keys = row.keys() - {"seed", "limit", "sampling", "temperature", "top_p", "presence_penalty"}
    prefix = ""
    if "sampling" in row or {"temperature", "top_p", "presence_penalty"} & row.keys():
        check("seed" in row and type(row["seed"]) is int and row["seed"] >= 0, "sampling requires a seed")
        if "sampling" in row:
            name = row["sampling"]
            check(isinstance(name, str) and name in PRESETS and
                  not ({"temperature", "top_p", "presence_penalty"} & row.keys()), "invalid sampling preset")
            temp, p, presence = PRESETS[name]
            if "messages" in row:
                thinking = name == "thinking"
                check(row.get("thinking", thinking) is thinking, "conflicting thinking mode")
                row = {**row, "thinking": thinking}
        else:
            temp, p, presence = row.get("temperature", 1), row.get("top_p", .95), row.get("presence_penalty", 0)
            check(all(type(x) in (int, float) for x in (temp, p, presence)) and
                  .01 <= temp <= 2 and .001 <= p <= 1 and 0 <= presence <= 2, "invalid sampling parameters")
            if presence:
                check(struct.pack("=f", presence) != bytes(4), "presence penalty underflows FP32")
        prefix = f"s {temp} {p} {presence} "
    if keys == {"ids"}:
        ids = row["ids"]
    elif keys == {"text"} and isinstance(row["text"], str):
        ids = tokenizer.encode(row["text"], special=False)
    elif keys in ({"messages"}, {"messages", "thinking"}) and type(row.get("thinking", False)) is bool:
        ids = tokenizer.chat(row["messages"], thinking=row.get("thinking", False))
    else:
        raise ValueError("expected ids, text or messages")
    limit, seed = row.get("limit", 8), row.get("seed", -1)
    check(isinstance(ids, list) and 1 <= len(ids) <= capacity and
          all(type(i) is int and 0 <= i < len(tokenizer.pieces) for i in ids), "invalid Swift token IDs")
    check(type(limit) is int and 1 <= limit <= capacity+1-len(ids), "Swift short context exceeded")
    if speculative:
        check(len(ids)+limit <= (context or 64), "DFlash short context exceeded")
    check(type(seed) is int and -1 <= seed < 2**32, "invalid seed")
    return prefix + " ".join(map(str, (len(ids), limit, seed, *ids)))


def render(lines, tokenizer, output):
    case, index, stopped = 0, 0, False
    for line in lines:
        if line.startswith("token "):
            _, c, j, token = line.split()
            c, j, token = int(c), int(j), int(token)
            if c == case+1 and index:
                output.write(b"\n")
                case, index, stopped = c, 0, False
            check((c, j) == (case, index) and not stopped, "out-of-order Swift stream")
            stopped = token in END
            if not stopped:
                output.write(tokenizer.decode([token]))
            output.flush()
            index += 1
        elif line.strip() == "replay passed":
            check(index, "empty Swift stream")
            return
    raise ValueError("incomplete Swift stream")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="first Swift Q8_0 GGUF shard")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=Path, help="new run directory, one to four JSON requests on stdin")
    mode.add_argument("--render", action="store_true", help="decode native token lines from stdin")
    parser.add_argument("--draft", type=Path, help="DFlash2 Q8_0 companion for --prepare")
    parser.add_argument("--depth", type=int, choices=(2, 4, 6), help="speculative depth for --draft")
    parser.add_argument("--context", type=int, choices=CONTEXTS, help="target and draft capacity for --prepare")
    parser.add_argument("--prefill-chunk", type=int, choices=PREFILL_CHUNKS,
                        help="aligned prompt rows per block after the opening pass (requires --context). "
                             "28 requires --context 4096. Contexts above 4096 require 14")
    args = parser.parse_args()
    if args.prefill_chunk and not args.context:
        parser.error("use --prefill-chunk with --context")
    if args.prefill_chunk == 28 and args.context != 4096:
        parser.error("--prefill-chunk 28 requires --context 4096")
    if args.context in (8192, 16384, 32768) and args.prefill_chunk != 14:
        parser.error("--context above 4096 requires --prefill-chunk 14")
    if args.context and args.render:
        parser.error("use --context with --prepare")
    if (args.draft is None) != (args.depth is None) or (args.draft and args.render):
        parser.error("use --draft and --depth together with --prepare")
    meta = read_shards(args.first, headers_only=True)[0]
    tokenizer = SwiftTokenizer(meta)
    if args.render:
        render(sys.stdin, tokenizer, sys.stdout.buffer)
        return
    rows = []
    # Standard JSON needs up to eight bytes per token ID, plus the request fields.
    line_limit = max(65536, 8 * (args.context or 0) + 1024)
    while line := sys.stdin.buffer.readline(line_limit + 1):
        check(len(line) <= line_limit and len(rows) < 4, "oversized Swift request batch")
        rows.append(request(json.loads(line), tokenizer, speculative=args.draft is not None,
                            context=args.context, prefill_chunk=args.prefill_chunk))
    check(rows, "empty Swift request batch")
    index = io.StringIO()
    write_index(args.first, index, indexed=args.context is not None and args.context > 2048)
    draft = io.StringIO()
    if args.draft:
        write_draft_index(args.draft, meta, draft)
    args.prepare.mkdir(mode=0o700)
    if args.context:
        chunk = f" {args.prefill_chunk}" if args.prefill_chunk else ""
        (args.prepare / "context.txt").write_text(f"{args.context}{chunk}\n")
    if args.draft:
        (args.prepare / "draft.txt").write_text(draft.getvalue())
        (args.prepare / "depth.txt").write_text(f"{args.depth}\n")
    (args.prepare / "weights.txt").write_text(index.getvalue())
    (args.prepare / "requests.txt").write_text("\n".join([str(len(rows)), *rows, ""]))


if __name__ == "__main__":
    main()
