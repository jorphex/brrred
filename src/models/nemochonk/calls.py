"""Decode complete NemoChonk [TOOL_CALLS]name[ARGS]json frames."""

import json

from src.core.gguf import check
from src.models.glimmer.functions import _check_json, _unique
from src.models.nemochonk.chat import ARGS, FIRST_TEXT


def parse_call(tokenizer, frame_ids, schemas):
    """Parse one complete tool call frame (between [TOOL_CALLS] and next [TOOL_CALLS] or EOS)."""
    check(schemas and frame_ids, "empty or unexpected NemoChonk tool call")
    try:
        split = frame_ids.index(ARGS)
    except ValueError:
        raise ValueError("missing [ARGS] in NemoChonk tool call") from None
    name_ids = frame_ids[:split]
    arg_ids = frame_ids[split + 1:]
    check(name_ids and all(t >= FIRST_TEXT for t in name_ids) and all(t >= FIRST_TEXT for t in arg_ids),
          "unexpected control token in NemoChonk tool call")
    name = tokenizer.decode(name_ids).decode("utf-8")
    check(name in schemas, "unknown NemoChonk tool name")
    raw = tokenizer.decode(arg_ids).decode("utf-8").strip()
    try:
        args = json.loads(raw or "{}", object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        raise ValueError("malformed NemoChonk tool JSON arguments") from None
    check(isinstance(args, dict), "expected JSON object for NemoChonk tool arguments")
    _check_json(args)
    return name, json.dumps(args, ensure_ascii=False, separators=(",", ":"))
