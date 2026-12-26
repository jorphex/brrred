"""Decode complete ATEM tool turns only from explicit assistant recipients."""

import json
import logging
import re

from src.core.gguf import check
from src.models.glimmer.chat import BOS, END
from src.models.glimmer.functions import parameter_value, validate_arguments

_LOG = logging.getLogger(__name__)
PARAMETER = re.compile(r'<atem:parameter name="([A-Za-z0-9_-]+)">(.*?)</atem:parameter>\s*', re.S)
PARAMETER_LENIENT = re.compile(
    r'<atem:parameter name="([A-Za-z0-9_-]+)">(.*?)</atem:parameter>\s*(?=<atem:parameter name="[A-Za-z0-9_-]+">|$)',
    re.S,
)


def _arguments(name, schema, text, *, allow_atem=False):
    start = f'<atem:function_calls>\n<atem:invoke name="{name}">\n'
    end = '</atem:invoke>\n</atem:function_calls>'
    text = text.strip()
    check(text.startswith(start) and text.endswith(end), "malformed tool call")
    params = text[len(start):-len(end)]
    props = schema.get("properties", {})
    pattern = PARAMETER_LENIENT if allow_atem else PARAMETER
    args = {}
    pos = 0
    while pos < len(params):
        match = pattern.match(params, pos)
        check(match is not None, "malformed tool parameter")
        key, value = match.groups()
        check(key not in args, "duplicate tool parameter")
        args[key] = parameter_value(props.get(key, {}), value, allow_atem=allow_atem)
        pos = match.end()
    validate_arguments(schema, args, allow_atem=allow_atem)
    return json.dumps(args, ensure_ascii=False, separators=(",", ":"))


def recipient(tokenizer, header_ids, *, first):
    # The generation prompt ends immediately after the first assistant role.
    prefix = b" to=" if first else b"assistant to="
    header = tokenizer.decode(header_ids)
    check(header.startswith(prefix), "invalid recipient header")
    return header[len(prefix):].decode()


def _frame(tokenizer, ids, first):
    check(ids and ids[-1] in END and all(type(t) is int for t in ids), "invalid or incomplete assistant frame")
    if not first:
        check(ids[0] == 200022, "missing assistant start")
        ids = ids[1:]
    split = ids.index(200023)
    # Only native control IDs delimit messages. Literal marker text is data.
    check(all(0 <= token < BOS for token in ids[:split] + ids[split+1:-1]), "unexpected control marker")
    name = recipient(tokenizer, ids[:split], first=first)
    return name, ids[split+1:-1]


def _tool_call(tokenizer, name, body, schemas, *, lenient=False):
    known = bool(schemas and name in schemas)
    if not known:
        check(lenient, "unknown tool recipient")
    schema = schemas[name] if known else {"additionalProperties": True}
    raw = tokenizer.decode(body).decode("utf-8", errors="replace" if lenient else "strict")
    try:
        return name, _arguments(name, schema, raw)
    except ValueError as exc:
        if not lenient:
            raise
        # First retry allowing literal <atem: text inside otherwise valid parameters (e.g. code edits).
        try:
            parsed = _arguments(name, schema, raw, allow_atem=True)
            _LOG.warning("Glimmer tool call %s contained literal ATEM text; recovered valid JSON arguments", name)
            return name, parsed
        except ValueError:
            pass
        _LOG.warning("Glimmer malformed tool call %s (%s); passing raw arguments to client (preview=%r)",
                     name, exc, raw[:200])
        return name, raw


def parse_frame(tokenizer, ids, schemas, *, first, lenient=False):
    """Parse exactly one complete tool message, including its native end token."""
    name, body = _frame(tokenizer, ids, first)
    return _tool_call(tokenizer, name, body, schemas, lenient=lenient)


def parse_calls(tokenizer, ids, schemas):
    calls = []
    start = 0
    public = False
    for end, token in enumerate(ids):
        if token not in END:
            continue
        name, body = _frame(tokenizer, ids[start:end+1], start == 0)
        if name == "user":
            public = True
        elif name not in ("self", "commentary"):
            calls.append(_tool_call(tokenizer, name, body, schemas))
        start = end+1
    check(start == len(ids), "incomplete assistant frame")
    check(not (public and calls), "mixed text and tool calls")
    return tuple(calls)
