"""Text Chat Completions requests and visible assistant text for pinned native decoders."""

import codecs
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import chain, pairwise
import secrets
import struct

from src.core.gguf import check
from src.hip.chat import END as SWIFT_END
from src.models.glimmer.calls import parse_calls
from src.models.glimmer.channels import Delta
from src.models.glimmer.frames import SAMPLE_DEPTHS
from src.models.glimmer.functions import _check_json, normalize_content, prepare_tools
from src.models.glimmer.chat import BOS, CHAT_CONTEXT, END as GLIMMER_END, WIDE_CONTEXT
from src.models.nemochonk.calls import parse_call as parse_nemo_call
from src.models.nemochonk.chat import (
    ARGS as NEMO_ARGS,
    END_THINK as NEMO_END_THINK,
    EOS as NEMO_EOS,
    FIRST_TEXT as NEMO_FIRST_TEXT,
    THINK as NEMO_THINK,
    TOOL_CALLS as NEMO_TOOL_CALLS,
)


MODELS = {
    "swift": "swift-qwen4-35b-q8",
    "glimmer": "muse-glimmer-1.5-30b-int4",
    "nemochonk": "nemochonk-nano-95b-mxfp4",
    "hy41": "hy4.1-flash-mxfp4",
}
FIELDS = {"messages", "max_tokens", "max_completion_tokens", "reasoning_effort", "seed", "temperature",
          "top_p", "top_k", "presence_penalty"}


@dataclass(frozen=True)
class ToolCalls:
    calls: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ChatRequest:
    ids: list[int]
    limit: int
    row: dict
    thinking: bool
    schemas: dict | None = None
    stop: tuple[str, ...] = ()
    parallel: bool = True
    images: tuple = ()

    @property
    def prompt_tokens(self):
        return len(self.ids)


def _expand_vision_ids(ids, raw_images):
    if not raw_images:
        return ids, ()
    from src.models.glimmer.vision import IMAGE_END_TOKEN, IMAGE_PATCH_TOKEN, IMAGE_START_TOKEN

    out = []
    spans = []
    img_idx = 0
    for tok in ids:
        if tok == IMAGE_PATCH_TOKEN:
            check(img_idx < len(raw_images), "unexpected vision placeholder in prompt")
            h_p, w_p, rgb = raw_images[img_idx]
            img_idx += 1
            n_vis = (h_p // 2) * (w_p // 2)
            out.append(IMAGE_START_TOKEN)
            offset = len(out)
            out.extend([IMAGE_PATCH_TOKEN] * n_vis)
            out.append(IMAGE_END_TOKEN)
            spans.append((offset, h_p, w_p, rgb))
        else:
            out.append(tok)
    check(img_idx == len(raw_images), "image placeholder mismatch")
    return out, tuple(spans)


def _messages(messages, *, extended=False, continue_final=False, images_out=None):
    check(isinstance(messages, list) and messages and (extended or len(messages) <= 16),
          "expected messages" if extended else "expected 1 to 16 messages")
    result = []
    for msg in messages:
        check(isinstance(msg, dict), "expected a chat message")
        fields = msg.keys()
        if extended and "reasoning_content" in msg:
            reasoning = msg["reasoning_content"]
            check(msg.get("role") == "assistant" and (reasoning is None or isinstance(reasoning, str)),
                  "expected assistant reasoning text or null")
            fields = fields - {"reasoning_content"}
        check(fields == {"role", "content"} and msg["role"] in ("system", "developer", "user", "assistant"),
              "expected text chat role and content")
        result.append(msg | {"content": normalize_content(
            msg["content"], images_out=images_out if msg["role"] == "user" else None)})
    if continue_final:
        check(result[-1]["role"] == "assistant", "continue_final_message requires last message to be assistant")
    else:
        check(result[-1]["role"] == "user", "last message must be from the user")
    return result


def _sampling(body, swift, *, extended=False):
    temp, p, k = body.get("temperature", 1), body.get("top_p", .95), body.get("top_k", 20)
    check(type(temp) in (int, float) and (temp == 0 or .01 <= temp <= 2), "temperature must be 0 or 0.01 to 2")
    check(type(p) in (int, float) and .001 <= p <= 1, "top_p must be 0.001 to 1")
    check(type(k) is int and (k == 20 or not swift and (k == 64 or extended and 1 <= k <= 64)),
          "unsupported top_k for this model")
    bound = 2**32 if swift else 2**32 - 1
    seed = body.get("seed")
    if "seed" in body:
        check(type(seed) is int and 0 <= seed < bound, f"seed must be 0 to {bound - 1}")
    penalty = body.get("presence_penalty", 0)
    check(type(penalty) in (int, float) and (penalty == 0 or
          swift and temp > 0 and 0 < penalty <= 2 and struct.pack("=f", penalty) != bytes(4)),
          "nonzero presence_penalty requires Swift sampling and a positive FP32 value up to 2")
    if temp == 0:
        return {}
    row = {"temperature": temp, "top_p": p, "seed": secrets.randbelow(bound) if seed is None else seed}
    if penalty:
        row["presence_penalty"] = penalty
    if not swift:
        row["top_k"] = k
    return row


def _response_schema(body):
    rf = body.get("response_format")
    if rf is None:
        return None
    check(isinstance(rf, dict) and isinstance(rf.get("type"), str), "invalid response_format")
    kind = rf["type"]
    if kind == "text":
        check(rf.keys() == {"type"}, "invalid text response_format")
        return None
    if kind == "json_object":
        check(rf.keys() == {"type"}, "invalid json_object response_format")
        return {"type": "object"}
    check(kind == "json_schema" and rf.keys() == {"type", "json_schema"}, "unsupported response_format")
    spec = rf["json_schema"]
    check(isinstance(spec, dict) and isinstance(spec.get("name"), str) and spec["name"]
          and isinstance(spec.get("schema"), dict)
          and spec.keys() <= {"name", "description", "schema", "strict"}, "invalid json_schema response_format")
    _check_json(spec["schema"])
    return spec["schema"]
def _nemo_tools(messages, tools):
    """Validate OpenAI tool definitions and normalize tool history for NemoChonk (accepts full JSON Schema)."""
    check(isinstance(tools, list) and 1 <= len(tools) <= 128, "expected 1 to 128 function tools")
    _check_json(tools)
    schemas = {}
    for tool in tools:
        check(isinstance(tool, dict) and tool.get("type") == "function", "expected a function tool")
        fn = tool.get("function")
        check(isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]
              and fn["name"] not in schemas, "invalid or duplicate function name")
        params = fn.get("parameters")
        check(params is None or isinstance(params, dict), "invalid function parameters")
        schemas[fn["name"]] = params or {}
    return _nemo_messages(messages), schemas


_NEMO_EFFORT = {
    "none": "low", "off": "low", "no_think": "low", "minimal": "low", "low": "low",
    "medium": "high", "high": "high",
    "xhigh": "max", "max": "max",
}


def _nemo_messages(messages):
    check(isinstance(messages, list) and messages, "expected messages")
    result = []
    for msg in messages:
        check(isinstance(msg, dict), "expected a chat message")
        role = msg.get("role")
        check(role in ("system", "developer", "user", "assistant", "tool"), "unsupported message role")
        content = msg.get("content")
        norm = "" if content is None else normalize_content(content)
        item = {"role": role, "content": norm}
        if role == "assistant" and msg.get("reasoning_content"):
            item["reasoning_content"] = str(msg["reasoning_content"])
        if role == "assistant" and msg.get("tool_calls"):
            item["tool_calls"] = msg["tool_calls"]
        if role == "tool" and msg.get("tool_call_id") is not None:
            item["tool_call_id"] = str(msg["tool_call_id"])
        result.append(item)
    return result


def _nemo_sampling(body):
    temp = body.get("temperature", 1)
    if temp is None:
        temp = 1
    p = body.get("top_p", .95)
    if p is None:
        p = .95
    k = body.get("top_k")
    if k is None or k == 0 or k == -1:
        k = 64
    min_p = body.get("min_p", 0.0)
    if min_p is None:
        min_p = 0.0
    check(type(temp) in (int, float) and (temp == 0 or .01 <= temp <= 2), "temperature must be 0 or 0.01 to 2")
    check(type(p) in (int, float) and .001 <= p <= 1, "top_p must be 0.001 to 1")
    check(type(k) is int and k >= 1, "top_k must be a positive integer (or 0/-1 to disable)")
    check(type(min_p) in (int, float) and 0 <= min_p <= 1, "min_p must be 0 to 1")
    k = min(k, 64)
    bound = 2**32 - 1
    seed = body.get("seed")
    if seed is not None:
        check(type(seed) is int, "seed must be an integer")
        seed = seed % bound
    if temp == 0:
        return {}
    return {"temperature": temp, "top_p": p, "top_k": k, "min_p": float(min_p),
            "seed": secrets.randbelow(bound) if seed is None else seed}


def _options(body, *, lenient=False, allow_logprobs=False):
    check(lenient or body.get("store", False) is False, "storing completions is unsupported")
    stops = body.get("stop")
    if stops is None:
        stops = []
    elif isinstance(stops, str):
        stops = [stops]
    check(isinstance(stops, list) and len(stops) <= 4 and all(isinstance(s, str) and s for s in stops),
          "stop must contain at most four nonempty strings")
    if not lenient:
        for field in ("frequency_penalty", "min_p"):
            value = body.get(field, 0)
            check(type(value) in (int, float) and value == 0, f"only zero {field} is supported")
        if not allow_logprobs:
            for field in ("continue_final_message", "logprobs"):
                value = body.get(field, False)
                check(value is False or value is None, f"{field} is only supported on NemoChonk and Glimmer")
            check(body.get("top_logprobs") is None, "top_logprobs is only supported on NemoChonk and Glimmer")
        check(type(body.get("parallel_tool_calls", True)) is bool, "expected boolean parallel_tool_calls")
        check(body.get("tool_choice", "auto") in ("none", "auto"), "only automatic or disabled tools are supported")
    return tuple(stops)


class ChatModel:
    swift_context = 4096
    glimmer_context = CHAT_CONTEXT
    hy41_context = 262144
    max_output_tokens = 128
    production = False
    has_vision = False

    def __init__(self, family, tokenizer, depth=0):
        check(family in MODELS, "unsupported chat model")
        check(type(depth) is int and (depth in (0, 4) or family == "swift" and depth in (2, 6)
              or family == "nemochonk" and depth in (0, 1)
              or family == "hy41" and depth in (0, 4, 5, 6, 7)
              or family == "glimmer" and self.production and depth in SAMPLE_DEPTHS), "unsupported depth")
        self.family = family
        self.id = MODELS[family]
        self.tokenizer = tokenizer
        self.depth = depth

    def prepare(self, body: dict) -> ChatRequest:
        check(isinstance(body, dict), "expected a request object")
        nemochonk = self.family == "nemochonk"
        hy41 = self.family == "hy41"
        lenient = self.production and (nemochonk or hy41)
        extra = body.keys() - FIELDS
        use_tools = self.family in ("glimmer", "nemochonk", "hy41") and bool(body.get("tools"))
        stops = ()
        if self.production:
            stops = _options(body, lenient=lenient, allow_logprobs=self.family != "swift")
            extra -= {"stop", "parallel_tool_calls", "tool_choice", "frequency_penalty", "min_p",
                      "continue_final_message", "logprobs", "top_logprobs",
                      "user", "metadata", "store", "response_format"}
            if nemochonk or hy41:
                extra.clear()
            if body.get("tools") == []:
                extra.discard("tools")
                use_tools = False
        if use_tools:
            extra -= {"tools", "tool_choice"}
            check(self.production or body.get("tool_choice", "auto") == "auto", "only automatic tool selection is supported")
        if extra:
            raise ValueError(f"unsupported chat field: {min(extra)!a}")
        check(lenient or "max_tokens" not in body or "max_completion_tokens" not in body, "specify only one output limit")
        maximum = self.max_output_tokens
        default_limit = min(4096, maximum) if lenient else min(128, maximum)
        raw_limit = body.get("max_completion_tokens")
        if raw_limit is None:
            raw_limit = body.get("max_tokens")
        limit = default_limit if raw_limit is None else raw_limit
        check(type(limit) is int and limit >= 1, f"output limit must be 1 to {maximum}")
        if lenient:
            limit = min(limit, maximum)
        else:
            check(limit <= maximum, f"output limit must be 1 to {maximum}")
        swift = self.family == "swift"
        sampling = None if hy41 else (_nemo_sampling(body) if lenient else _sampling(body, swift, extended=self.production))
        raw_images = [] if (self.family == "glimmer" and self.has_vision) else None
        vision_spans = ()
        if hy41:
            from src.models.hy41.vision import expand_vision_ids, extract_hy41_images
            raw_msgs = body.get("messages")
            check(isinstance(raw_msgs, list) and raw_msgs, "expected messages")
            messages, hy41_imgs = extract_hy41_images(raw_msgs)
        elif lenient:
            messages = body.get("messages") if use_tools else _nemo_messages(body.get("messages"))
        else:
            cf = bool(body.get("continue_final_message", False)) if (self.production and not swift) else False
            messages = body.get("messages") if use_tools else _messages(body.get("messages"), extended=self.production,
                                                                        continue_final=cf, images_out=raw_images)
        schemas = None
        effort = body.get("reasoning_effort")
        if effort is None and lenient:
            if isinstance(body.get("reasoning"), dict) and body["reasoning"].get("effort") is not None:
                effort = body["reasoning"]["effort"]
            elif isinstance(body.get("chat_template_kwargs"), dict) and body["chat_template_kwargs"].get("reasoning_effort") is not None:
                effort = body["chat_template_kwargs"]["reasoning_effort"]
        if effort is None:
            effort = "high" if (swift or nemochonk or hy41) else "xhigh"
        if lenient:
            effort = _NEMO_EFFORT.get(str(effort).lower(), "high")
        if hy41:
            import math as _math
            hy41_ctx = self.hy41_context
            continue_final = body.get("continue_final_message", False)
            check(isinstance(continue_final, bool), "continue_final_message must be a boolean")
            json_schema = _response_schema(body) if self.production else None
            if json_schema is not None:
                import json as _json
                note = "Return only valid JSON matching this JSON Schema:\n" + _json.dumps(json_schema, separators=(",", ":"))
                # Append to the last user message when possible to preserve leading system KV prefix reuse.
                if messages and messages[-1].get("role") == "user" and isinstance(messages[-1].get("content"), str):
                    messages = [*messages[:-1], {**messages[-1], "content": messages[-1]["content"] + "\n\n" + note}]
                else:
                    messages = [{"role": "system", "content": note}, *messages]
            want_lp = body.get("logprobs", False) if self.production else False
            check(isinstance(want_lp, bool), "logprobs must be a boolean")
            top_lp = body.get("top_logprobs") if self.production else None
            if top_lp is not None:
                check(want_lp, "top_logprobs requires logprobs=true")
                check(type(top_lp) is int and 0 <= top_lp <= 20, "top_logprobs must be 0 to 20")
            n_lp = (1 + (top_lp or 0)) if want_lp else 0
            tools = body.get("tools") if (use_tools and body.get("tool_choice") != "none") else None
            no_think = effort in ("off", "low", "no_think")
            ids = self.tokenizer.encode_chat(
                messages, tools=tools,
                reasoning_effort="no_think" if no_think else "high",
                continue_final=continue_final,
            )
            if hy41_imgs:
                ids, vision_spans = expand_vision_ids(ids, hy41_imgs)
            if len(ids) < hy41_ctx and len(ids) + limit > hy41_ctx:
                limit = hy41_ctx - len(ids)
            check(len(ids) + limit <= hy41_ctx, f"HY4.1 prompt plus output limit exceeds {hy41_ctx} tokens")

            def _hy_float(key, default):
                val = body.get(key)
                if val is None:
                    return default
                check(type(val) in (int, float), f"{key} must be a number")
                fval = float(val)
                check(_math.isfinite(fval), f"{key} must be finite")
                return fval

            # Forward full sampling + penalty params for HY4.1 (generation_config defaults: temp=0.9, top_p=1.0)
            hy_temp = _hy_float("temperature", 0.9)
            check(hy_temp >= 0.0, "temperature must be >= 0")
            hy_top_p = _hy_float("top_p", 1.0)
            check(0.0 < hy_top_p <= 1.0, "top_p must be in (0, 1]")
            raw_top_k = body.get("top_k")
            if raw_top_k is None:
                hy_top_k = 0
            else:
                check(type(raw_top_k) is int, "top_k must be an integer")
                hy_top_k = 0 if raw_top_k <= 0 else raw_top_k
            hy_min_p = _hy_float("min_p", 0.0)
            check(0.0 <= hy_min_p <= 1.0, "min_p must be in [0, 1]")
            hy_pres = _hy_float("presence_penalty", 0.0)
            hy_freq = _hy_float("frequency_penalty", 0.0)
            raw_rep = body.get("repetition_penalty")
            if raw_rep is None:
                raw_rep = body.get("repeat_penalty")
            if raw_rep is None:
                hy_rep = 1.0
            else:
                check(type(raw_rep) in (int, float), "repetition_penalty must be a number")
                hy_rep = float(raw_rep)
                check(_math.isfinite(hy_rep) and hy_rep > 0.0, "repetition_penalty must be finite and > 0")
            raw_seed = body.get("seed")
            has_seed = raw_seed is not None
            if has_seed:
                check(type(raw_seed) is int, "seed must be an integer")
                hy_seed = int(raw_seed) & 0xFFFFFFFF
            else:
                hy_seed = 0
            row = {
                "ids": ids, "limit": limit, "depth": 0 if n_lp else self.depth,
                "temperature": hy_temp, "top_p": hy_top_p, "top_k": hy_top_k, "min_p": hy_min_p,
                "presence_penalty": hy_pres, "frequency_penalty": hy_freq,
                "repetition_penalty": hy_rep, "seed": hy_seed, "has_seed": has_seed,
            }
            if n_lp:
                row["n_logprobs"] = n_lp
            if continue_final:
                row["continue_final"] = True
            last_is_asst = bool(messages) and messages[-1].get("role") == "assistant"
            if continue_final:
                last_c = messages[-1].get("content", "") if last_is_asst else ""
                start_think = isinstance(last_c, str) and last_c.rfind("<think:opensource>") > last_c.rfind("</think:opensource>")
            else:
                start_think = (not no_think) and (not last_is_asst)
            return ChatRequest(ids, limit, row, start_think, None,
                               stops, body.get("parallel_tool_calls", True), vision_spans)
        if swift:
            json_schema = _response_schema(body) if self.production else None
            if json_schema is not None:
                import json as _json
                note = "Return only valid JSON matching this JSON Schema:\n" + _json.dumps(json_schema, separators=(",", ":"))
                messages = [{"role": "system", "content": note}, *messages]
            ids = self.tokenizer.chat_effort(messages, effort)
            check(len(ids) + limit <= self.swift_context,
                  f"Swift prompt plus output limit exceeds {self.swift_context} tokens")
            if self.production:
                sampling["depth"] = self.depth
        elif nemochonk:
            json_schema = _response_schema(body) if self.production else None
            continue_final = body.get("continue_final_message", False)
            check(isinstance(continue_final, bool), "continue_final_message must be a boolean")
            want_lp = body.get("logprobs", False)
            check(isinstance(want_lp, bool), "logprobs must be a boolean")
            top_lp = body.get("top_logprobs")
            if top_lp is not None:
                check(want_lp, "top_logprobs requires logprobs=true")
                check(type(top_lp) is int and 0 <= top_lp <= 20, "top_logprobs must be 0 to 20")
            n_lp = (1 + (top_lp or 0)) if want_lp else 0
            render_kw = {"continue_final": True} if continue_final else {}
            if use_tools:
                tools = body["tools"]
                messages, schemas = _nemo_tools(messages, tools)
                if body.get("tool_choice") == "none":
                    tools = schemas = None
                ids = self.tokenizer.render(messages, effort, tools=tools, json_schema=json_schema, **render_kw)
            else:
                ids = self.tokenizer.render(messages, effort, json_schema=json_schema, **render_kw) if lenient else (
                    self.tokenizer.chat(messages, effort=effort, extended=self.production, json_schema=json_schema))
            if lenient and len(ids) < WIDE_CONTEXT and len(ids) + limit > WIDE_CONTEXT:
                limit = WIDE_CONTEXT - len(ids)
            check(len(ids) + limit <= WIDE_CONTEXT,
                  f"NemoChonk prompt plus output limit exceeds {WIDE_CONTEXT} tokens")
            if self.production:
                sampling["depth"] = 0 if n_lp else self.depth
                if n_lp:
                    sampling["n_logprobs"] = n_lp
        else:
            json_schema = _response_schema(body) if self.production else None
            continue_final = body.get("continue_final_message", False) if self.production else False
            check(isinstance(continue_final, bool), "continue_final_message must be a boolean")
            want_lp = body.get("logprobs", False) if self.production else False
            check(isinstance(want_lp, bool), "logprobs must be a boolean")
            top_lp = body.get("top_logprobs") if self.production else None
            if top_lp is not None:
                check(want_lp, "top_logprobs requires logprobs=true")
                check(type(top_lp) is int and 0 <= top_lp <= 20, "top_logprobs must be 0 to 20")
            n_lp = (1 + (top_lp or 0)) if want_lp else 0
            if json_schema is not None:
                check(isinstance(messages, list), "expected messages")
                import json as _json
                note = "Return only valid JSON matching this JSON Schema:\n" + _json.dumps(json_schema, separators=(",", ":"))
                messages = [{"role": "system", "content": note}, *messages]
            if use_tools:
                tools = body["tools"]
                messages, schemas = prepare_tools(messages, tools, lenient=True, continue_final=continue_final,
                                                  images_out=raw_images)
                if body.get("tool_choice") == "none":
                    tools = schemas = None
                ids = self.tokenizer.render(messages, effort, tools=tools, continue_final=continue_final)
            elif raw_images or continue_final or (self.production and any("reasoning_content" in msg for msg in messages)):
                ids = self.tokenizer.render(messages, effort, continue_final=continue_final)
            else:
                ids = self.tokenizer.chat(messages, effort=effort)
            if raw_images:
                ids, vision_spans = _expand_vision_ids(ids, raw_images)
            check(len(ids) + limit <= self.glimmer_context,
                  f"Glimmer prompt plus output limit exceeds {self.glimmer_context} tokens")
            if self.depth:
                sampling["depth"] = 0 if n_lp else (
                    7 if self.glimmer_context == WIDE_CONTEXT and "seed" not in sampling else self.depth)
            if n_lp:
                sampling["n_logprobs"] = n_lp
            if continue_final:
                sampling["continue_final"] = True
        return ChatRequest(ids, limit, {"ids": ids, "limit": limit, **sampling}, effort != "off", schemas,
                           stops, body.get("parallel_tool_calls", True), vision_spans)

    def tokenize(self, body) -> list[int]:
        """Tokenize raw text (`content`/`prompt`) or a chat request (`messages`) without running the GPU."""
        check(isinstance(body, dict), "expected a JSON object")
        if "messages" in body:
            req = {k: v for k, v in body.items() if k not in ("max_tokens", "max_completion_tokens", "stream", "stream_options", "model")}
            req["max_tokens"] = 1
            return list(self.prepare(req).ids)
        if "content" in body or "prompt" in body:
            text = body["content"] if "content" in body else body["prompt"]
            check(isinstance(text, str), "expected string content or prompt")
            parse_special = body.get("parse_special", False)
            add_special = body.get("add_special", False)
            check(isinstance(parse_special, bool) and isinstance(add_special, bool), "expected boolean special flags")
            ids = list(self.tokenizer.encode(text, special=parse_special))
            bos = getattr(self.tokenizer, "bos", None)
            if add_special and bos is not None:
                ids = [bos, *ids]
            return ids
        raise ValueError("expected content, prompt, or messages")

    def detokenize(self, body) -> str:
        """Decode token IDs to UTF-8 text without running the GPU."""
        check(isinstance(body, dict) and isinstance(body.get("tokens"), list), "expected tokens list")
        return self.tokenizer.decode(body["tokens"]).decode("utf-8", errors="replace")

    def props(self) -> dict:
        """Return llama-server-compatible model metadata (context window and output limit)."""
        n_ctx = (self.swift_context if self.family == "swift"
                 else WIDE_CONTEXT if self.family == "nemochonk"
                 else self.hy41_context if self.family == "hy41"
                 else self.glimmer_context)
        info = {
            "model_alias": self.id,
            "default_generation_settings": {
                "n_ctx": n_ctx,
                "params": {"n_predict": self.max_output_tokens},
            },
            "total_slots": getattr(self, "total_slots", 1),
        }
        if self.has_vision:
            info["modalities"] = {"vision": True}
        return info

    def pieces(self, request: ChatRequest, ids: Iterable[int]) -> Iterator[str | ToolCalls | Delta | None]:
        """Count every draw and expose only final text."""
        if self.production and self.family == "nemochonk":
            yield from self._nemochonk_deltas(request, ids)
            return
        if request.schemas:
            # Drain the bounded native reply before releasing any executable arguments.
            ids = tuple(ids)
            parts = list(self._visible(request, ids))
            if parts[-1] is None:
                calls = parse_calls(self.tokenizer, ids, request.schemas)
                if calls:
                    for _ in ids[:-1]:
                        yield ""
                    yield ToolCalls(calls)
                    return
        else:
            parts = self._visible(request, ids)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        # Finish partial UTF-8 on the last visible draw before a channel change or stop.
        for part, following in pairwise(chain(parts, (None,))):
            if isinstance(part, Delta):
                yield part
                continue
            text = None if part is None else decoder.decode(part, final=not following)
            if self.production and self.family == "swift":
                yield Delta(content=text or "", stop=text is None)
            else:
                yield text

    def _visible(self, request, ids):
        swift = self.family == "swift"
        eos, eom, eot = GLIMMER_END
        stops = SWIFT_END if swift else (eos, eot)
        thinking = int(request.thinking)
        # The pinned Glimmer generation prompt ends immediately after the assistant role.
        header = b"assistant"
        visible = False
        stopped = invalid = False
        previous = None
        vocab = 248320 if swift else 202048
        count = 0
        for count, token in enumerate(ids, start=1):
            if invalid or stopped or count > request.limit or type(token) is not int or not 0 <= token < vocab:
                # The native iterator owns cleanup and postchecks even on malformed streams.
                invalid = True
                continue
            if token in stops:
                stopped = True
                yield None
                continue
            if swift:
                if token == 248068:  # <think>
                    thinking += 1
                elif token == 248069:  # </think>
                    thinking = max(0, thinking - 1)
                elif self.production and thinking and token < 248044:
                    yield Delta(reasoning=True)
                    continue
                visible = not thinking and token < 248044
            elif token >= BOS:
                visible = token == 200023 and header == b"assistant to=user"  # <|message|>
                header = b"" if token == 200022 and previous == eom else None  # <|start|> after <|eom|>
                previous = token
                yield b""
                continue
            elif header is not None:
                header += self.tokenizer.decode([token])
            previous = token
            yield self.tokenizer.decode([token]) if visible else b""
        if invalid:
            raise RuntimeError("invalid generated token stream")
        if not stopped and count != request.limit:
            raise RuntimeError("incomplete generated token stream")

    def _nemochonk_deltas(self, request, ids):
        r_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        c_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        thinking = stopped = invalid = in_call = False
        call_ids = []
        count = 0
        def _flush_call(stop=False, truncated=False):
            nonlocal in_call
            ids_copy = list(call_ids)
            call_ids.clear()
            in_call = False
            try:
                call = parse_nemo_call(self.tokenizer, ids_copy, request.schemas,
                                       allow_raw=True, truncated=truncated)
                return Delta(call=call, stop=stop)
            except ValueError:
                parts = ["[TOOL_CALLS]"]
                buf = []
                for t in ids_copy:
                    if t == NEMO_ARGS:
                        if buf:
                            parts.append(self.tokenizer.decode(buf).decode("utf-8", errors="replace"))
                            buf.clear()
                        parts.append("[ARGS]")
                    elif t >= NEMO_FIRST_TEXT:
                        buf.append(t)
                if buf:
                    parts.append(self.tokenizer.decode(buf).decode("utf-8", errors="replace"))
                return Delta(content="".join(parts), stop=stop)

        def _fmt_lp(lp_entries):
            if not lp_entries:
                return None
            tok_id, tok_lp = lp_entries[0]
            raw_b = self.tokenizer.decode([tok_id])
            top = []
            for tid, tlp in lp_entries[1:]:
                tb = self.tokenizer.decode([tid])
                top.append({"token": tb.decode("utf-8", errors="replace"), "logprob": float(tlp), "bytes": list(tb)})
            return {"token": raw_b.decode("utf-8", errors="replace"), "logprob": float(tok_lp),
                    "bytes": list(raw_b), "top_logprobs": top}

        for count, raw_item in enumerate(ids, start=1):
            if isinstance(raw_item, tuple):
                token, lp_entries = raw_item
            else:
                token, lp_entries = raw_item, None
            if invalid or stopped or count > request.limit or type(token) is not int or not 0 <= token < 262144:
                invalid = True
                continue
            last = count == request.limit
            if token == NEMO_EOS:
                stopped = True
                if in_call:
                    yield _flush_call(stop=True)
                elif thinking:
                    yield Delta(reasoning_content=r_dec.decode(b"", final=True), stop=True)
                else:
                    yield Delta(content=c_dec.decode(b"", final=True), stop=True)
            elif token == NEMO_TOOL_CALLS:
                if not request.schemas:
                    yield Delta()
                elif in_call:
                    yield _flush_call(stop=False)
                    in_call = True
                else:
                    flushed = r_dec.decode(b"", final=True) if thinking else c_dec.decode(b"", final=True)
                    thinking = False
                    in_call = True
                    yield Delta(content=flushed) if flushed else Delta()
            elif in_call:
                call_ids.append(token)
                yield _flush_call(stop=False, truncated=True) if last else Delta()
            elif token == NEMO_THINK:
                thinking = True
                yield Delta()
            elif token == NEMO_END_THINK and thinking:
                thinking = False
                yield Delta(reasoning_content=r_dec.decode(b"", final=True))
            elif token >= NEMO_FIRST_TEXT:
                raw = self.tokenizer.decode([token])
                if thinking:
                    yield Delta(reasoning_content=r_dec.decode(raw, final=last), reasoning=True)
                else:
                    yield Delta(content=c_dec.decode(raw, final=last), logprob=_fmt_lp(lp_entries))
            else:
                yield Delta()
        if invalid:
            raise RuntimeError("invalid generated token stream")
        if not stopped and count != request.limit:
            raise RuntimeError("incomplete generated token stream")
