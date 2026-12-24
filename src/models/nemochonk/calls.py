"""Decode complete NemoChonk [TOOL_CALLS]name[ARGS]json frames."""

import json

from src.core.gguf import check
from src.models.glimmer.functions import _check_json, _unique
from src.models.nemochonk.chat import ARGS, FIRST_TEXT


def parse_call(tokenizer, frame_ids, schemas, *, allow_raw=False, truncated=False):
    """Parse one complete tool call frame (between [TOOL_CALLS] and next [TOOL_CALLS] or EOS)."""
    check(schemas and frame_ids, "empty or unexpected NemoChonk tool call")
    try:
        split = frame_ids.index(ARGS)
    except ValueError:
        raise ValueError("missing [ARGS] in NemoChonk tool call") from None
    name_ids = frame_ids[:split]
    arg_ids = frame_ids[split + 1:]
    check(name_ids and all(t >= FIRST_TEXT for t in name_ids),
          "unexpected control token in NemoChonk tool call")
    if not allow_raw:
        check(all(t >= FIRST_TEXT for t in arg_ids),
              "unexpected control token in NemoChonk tool call")
    name = tokenizer.decode(name_ids).decode("utf-8", errors="replace" if allow_raw else "strict")
    check(name in schemas, "unknown NemoChonk tool name")
    clean_arg_ids = [t for t in arg_ids if t >= FIRST_TEXT] if allow_raw else arg_ids
    raw = tokenizer.decode(clean_arg_ids).decode("utf-8", errors="replace" if allow_raw else "strict").strip()
    if truncated and not raw:
        if allow_raw:
            return name, ""
        raise ValueError("truncated empty NemoChonk tool JSON arguments")
    try:
        args = json.loads(raw or "{}", object_pairs_hook=_unique)
        check(isinstance(args, dict), "expected JSON object for NemoChonk tool arguments")
        _check_json(args)
        return name, json.dumps(args, ensure_ascii=False, separators=(",", ":"))
    except (ValueError, RecursionError):
        if allow_raw:
            return name, raw
        raise ValueError("malformed NemoChonk tool JSON arguments") from None
