"""Validate Glimmer's function schemas and normalize OpenAI tool history."""

from collections import defaultdict, deque
import json
import math
import re

from src.core.gguf import check


NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
TYPES = {"string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,),
         "object": (dict,), "array": (list,), "null": (type(None),)}
FIELDS = {
    "type", "description", "title", "default", "enum", "const", "examples",
    "properties", "required", "additionalProperties", "minProperties", "maxProperties",
    "items", "minItems", "maxItems", "uniqueItems",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minLength", "maxLength", "pattern", "format",
    "anyOf", "oneOf", "nullable", "readOnly", "writeOnly", "deprecated",
}
_NUM_FIELDS = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf")
_INT_FIELDS = ("minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties")
_STR_FIELDS = ("description", "title", "pattern", "format")
_BOOL_FIELDS = ("uniqueItems", "nullable", "readOnly", "writeOnly", "deprecated")


def _named(name):
    return isinstance(name, str) and NAME.fullmatch(name)


def _check_json(value, *, allow_atem=False):
    if isinstance(value, str):
        value.encode()
        if not allow_atem:
            check("<atem:" not in value and "</atem:" not in value, "ATEM tags in function data")
    elif isinstance(value, list):
        for item in value:
            _check_json(item, allow_atem=allow_atem)
    elif isinstance(value, dict):
        for key, item in value.items():
            check(isinstance(key, str), "expected string object key")
            _check_json(key, allow_atem=allow_atem)
            _check_json(item, allow_atem=allow_atem)
    else:
        check(value is None or type(value) in (int, bool) or type(value) is float and math.isfinite(value),
              "expected finite JSON value")


def _escape_atem(value):
    if isinstance(value, str):
        return value.replace("<atem:", "< atem:").replace("</atem:", "</ atem:")
    if isinstance(value, list):
        return [_escape_atem(item) for item in value]
    if isinstance(value, dict):
        return {_escape_atem(k): _escape_atem(v) for k, v in value.items()}
    return value


def _enum_key(value):
    # JSON distinguishes true from 1, but considers 1 and 1.0 equal.
    return isinstance(value, bool), value


def _typed(kind, value):
    if isinstance(kind, list):
        return any(_typed(k, value) for k in kind)
    return type(value) in TYPES[kind] or (kind == "integer" and type(value) is float and value.is_integer())


def _schema(spec, *, root=False):
    check(isinstance(spec, dict) and spec.keys() <= FIELDS and
          all(isinstance(spec.get(k, ""), str) for k in _STR_FIELDS) and
          all(type(spec[k]) in (int, float) and math.isfinite(spec[k]) for k in _NUM_FIELDS if k in spec) and
          all(type(spec[k]) is int and spec[k] >= 0 for k in _INT_FIELDS if k in spec) and
          all(type(spec[k]) is bool for k in _BOOL_FIELDS if k in spec), "unsupported function schema")
    kind = spec.get("type")
    if "type" in spec:
        if isinstance(kind, list):
            check(kind and all(isinstance(k, str) and k in TYPES for k in kind) and len(set(kind)) == len(kind),
                  "unsupported parameter type")
        else:
            check(isinstance(kind, str) and kind in TYPES, "unsupported parameter type")
    if root:
        check(kind in (None, "object"), "expected object parameter schema")
    props = spec.get("properties", {})
    required = spec.get("required", [])
    extra = spec.get("additionalProperties", not root)
    check(isinstance(props, dict) and isinstance(extra, bool), "invalid object parameter schema")
    check(isinstance(required, list) and all(isinstance(k, str) and (k in props or extra)
          and (not root or _named(k)) for k in required)
          and len(set(required)) == len(required), "invalid required parameters")
    for key, child in props.items():
        check(not root or _named(key), "invalid parameter name")
        _schema(child)
    if "items" in spec:
        _schema(spec["items"])
    for keyword in ("anyOf", "oneOf"):
        if keyword in spec:
            branches = spec[keyword]
            check(isinstance(branches, list) and branches, "expected nonempty schema alternatives")
            for branch in branches:
                _schema(branch)
    if "enum" in spec:
        values = spec["enum"]
        check(isinstance(values, list) and values and all(not isinstance(v, (list, dict)) and
              (kind is None or _typed(kind, v)) for v in values), "invalid scalar parameter enum")
        check(len({_enum_key(v) for v in values}) == len(values), "duplicate parameter enum value")


def _schemas(tools):
    check(isinstance(tools, list) and 1 <= len(tools) <= 128, "expected 1 to 128 function tools")
    _check_json(tools)
    schemas = {}
    for tool in tools:
        check(isinstance(tool, dict) and tool.keys() == {"type", "function"} and tool["type"] == "function",
              "expected a function tool")
        fn = tool["function"]
        check(isinstance(fn, dict) and fn.keys() <= {"name", "description", "parameters", "strict"} and
              isinstance(fn.get("description", ""), str) and fn.get("strict", False) is False,
              "invalid or unsupported function schema")
        name = fn.get("name")
        check(_named(name) and name not in ("user", "self", "commentary") and name not in schemas,
              "invalid, reserved or duplicate function name")
        schema = fn.get("parameters", {})
        _schema(schema, root=True)
        schemas[name] = schema
    return schemas


def _matches(spec, value, *, root=False):
    if "type" in spec:
        if not (_typed(spec["type"], value) or (value is None and spec.get("nullable") is True)):
            return False
    if "const" in spec and _enum_key(value) != _enum_key(spec["const"]):
        return False
    if "enum" in spec and not any(_enum_key(value) == _enum_key(item) for item in spec["enum"]):
        return False
    if "anyOf" in spec and not any(_matches(branch, value) for branch in spec["anyOf"]):
        return False
    if "oneOf" in spec and sum(_matches(branch, value) for branch in spec["oneOf"]) != 1:
        return False
    if isinstance(value, dict):
        # The pinned template adds additionalProperties:false only at the root.
        props = spec.get("properties", {})
        if not all(k in value for k in spec.get("required", [])):
            return False
        if not spec.get("additionalProperties", not root) and not value.keys() <= props.keys():
            return False
        return all(_matches(props[k], v) for k, v in value.items() if k in props)
    if isinstance(value, list) and "items" in spec:
        return all(_matches(spec["items"], v) for v in value)
    return True


def validate_arguments(schema, args, *, allow_atem=False):
    try:
        _check_json(args, allow_atem=allow_atem)
        check(isinstance(args, dict) and all(map(_named, args)) and _matches(schema, args, root=True),
              "function arguments do not match schema")
    except RecursionError:
        raise ValueError("function arguments nested too deeply") from None


def _unique(pairs):
    args = dict(pairs)
    check(len(args) == len(pairs), "duplicate function argument")
    return args


def parameter_value(spec, text, *, allow_atem=False):
    # ATEM strings are literal. For a union, prefer a matching typed JSON
    # value (e.g. null) and keep quotes and whitespace on the string branch.
    if spec.get("type") == "string":
        return text
    try:
        value = json.loads(text, object_pairs_hook=_unique)
        _check_json(value, allow_atem=allow_atem)
        return text if isinstance(value, str) or not _matches(spec, value) else value
    except json.JSONDecodeError:
        return text
    except RecursionError:
        raise ValueError("function parameter nested too deeply") from None


def _call(call, schemas, *, lenient=False):
    check(isinstance(call, dict) and call.keys() == {"id", "type", "function"} and call["type"] == "function"
          and isinstance(call["id"], str) and call["id"].strip(), "expected a function call with an id")
    fn = call["function"]
    check(isinstance(fn, dict) and fn.keys() == {"name", "arguments"} and isinstance(fn["name"], str)
          and (fn["name"] in schemas or (lenient and _named(fn["name"])))
          and isinstance(fn["arguments"], str), "invalid or unknown function call")
    try:
        args = json.loads(fn["arguments"], object_pairs_hook=_unique)
        _check_json(args, allow_atem=lenient)
        check(isinstance(args, dict) and all(map(_named, args)), "expected JSON object function arguments")
    except (ValueError, RecursionError):
        if not lenient:
            raise ValueError("expected JSON function arguments with unique keys") from None
        args = {"_raw": fn["arguments"]}
    if lenient:
        args = _escape_atem(args)
    return call | {"function": fn | {"arguments": args}}


def _extract_image_url(part):
    kind = part.get("type")
    if kind == "image_url":
        check(part.keys() == {"type", "image_url"}, "invalid image_url content part")
        val = part["image_url"]
        if isinstance(val, dict):
            check(val.keys() <= {"url", "detail"} and "url" in val, "invalid image_url object")
            return val["url"]
        return val
    if kind in ("image", "input_image"):
        val = part.get("image_url", part.get("url"))
        if isinstance(val, dict):
            return val.get("url")
        return val
    return None


def normalize_content(value, *, images_out=None):
    if isinstance(value, list):
        if images_out is None:
            check(value and all(isinstance(p, dict) and p.keys() == {"type", "text"} and
                                p["type"] == "text" and isinstance(p["text"], str) for p in value),
                  "only text content parts are supported")
            return "".join(p["text"] for p in value)
        from src.models.glimmer.vision import preprocess_image

        check(bool(value), "content parts must be nonempty")
        parts = []
        has_img = False
        for p in value:
            check(isinstance(p, dict), "expected content part object")
            kind = p.get("type")
            if kind == "text":
                check(p.keys() == {"type", "text"} and isinstance(p["text"], str), "invalid text content part")
                parts.append({"type": "text", "text": p["text"]})
            elif kind in ("image_url", "image", "input_image"):
                url = _extract_image_url(p)
                images_out.append(preprocess_image(url))
                parts.append({"type": "image"})
                has_img = True
            else:
                raise ValueError(f"unsupported content part type: {kind!r}")
        if not has_img:
            return "".join(p["text"] for p in parts)
        return parts
    check(isinstance(value, str), "expected text content")
    return value


def prepare_tools(messages, tools, *, lenient=False, continue_final=False, images_out=None):
    try:
        schemas = _schemas(tools)
    except RecursionError:
        raise ValueError("function schema nested too deeply") from None
    check(isinstance(messages, list) and messages, "expected chat messages")
    result = []
    seen, pending = set(), {}
    order, replies, slots = defaultdict(deque), {}, []
    for msg in messages:
        check(isinstance(msg, dict), "expected a chat message")
        role, content = msg.get("role"), msg.get("content")
        if role == "tool":
            key = msg.get("tool_call_id")
            check(msg.keys() <= {"role", "tool_call_id", "content", "name"} and
                  {"role", "tool_call_id", "content"} <= msg.keys() and
                  isinstance(key, str) and key in pending,
                  "expected a result for a pending tool call")
            name = pending.pop(key)
            if "name" in msg:
                check(isinstance(msg["name"], str) and msg["name"] == name,
                      "tool result name does not match pending tool call")
            replies[key] = msg | {"name": name, "content": normalize_content(content, images_out=images_out)}
            slots.append(name)
            # Jinja labels results by name only. Preserve interleaving across
            # functions, but pair repeated calls with results in call order.
            if not pending:
                result.extend(replies[order[name].popleft()] for name in slots)
                replies.clear()
                slots.clear()
            continue
        check(not pending, "missing tool results")
        fields = msg.keys()
        if "reasoning_content" in msg:
            reasoning = msg["reasoning_content"]
            check(role == "assistant" and (reasoning is None or isinstance(reasoning, str)),
                  "expected assistant reasoning text or null")
            fields = fields - {"reasoning_content"}
        if role == "assistant" and "tool_calls" in msg:
            calls = msg["tool_calls"]
            check(fields <= {"role", "tool_calls", "content"} and isinstance(calls, list) and calls,
                  "expected assistant tool calls")
            calls = [_call(call, schemas, lenient=lenient) for call in calls]
            for call in calls:
                check(call["id"] not in seen, "duplicate tool call id")
                seen.add(call["id"])
                name = call["function"]["name"]
                pending[call["id"]] = name
                order[name].append(call["id"])
            msg = msg | {"tool_calls": calls}
            if content is None:
                content = ""
        else:
            check(fields == {"role", "content"} and role in ("system", "developer", "user", "assistant"),
                  "expected text chat role and content")
        result.append(msg | {"content": normalize_content(content, images_out=images_out if role == "user" else None)})
    if continue_final:
        check(not pending and result[-1]["role"] == "assistant" and "tool_calls" not in result[-1],
              "continue_final_message requires last message to be assistant text")
    else:
        check(not pending and result[-1]["role"] in ("user", "tool"), "expected user message or complete tool results")
    return result, schemas
