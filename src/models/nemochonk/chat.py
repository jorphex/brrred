"""Short text chats for the NemoChonk Nano Preview vocabulary pinned by layout.target."""

from hashlib import sha256
from itertools import groupby
import json
import re
import unicodedata

from src.core.gguf import check
from src.core.tokens import Tokenizer

BOS, EOS = 1, 2
INST, END_INST = 3, 4
AVAIL_TOOLS, END_AVAIL_TOOLS = 5, 6
TOOL_RESULTS, END_TOOL_RESULTS = 7, 8
TOOL_CALLS = 9
SYSTEM, END_SYSTEM = 17, 18
ARGS = 32
THINK, END_THINK = 34, 35
SETTINGS, END_SETTINGS = 36, 37
FIRST_TEXT = 1000
TEMPLATE = "4cd6d842cba2a13e460a2049cc8ced4a0dfcae4daf37648e20240170dc368986"

# tekken-num3 uses ASCII case boundaries and groups numbers from the right.
PIECES = re.compile(
    r"[^\r\nA-Za-z0-9~]?(?:[A-Z~@]*[a-z~@]+|[A-Z~@]+[a-z~@]*)"
    r"|[0-9]{1,3}(?=(?:[0-9]{3})*(?![0-9]))"
    r"| ?[^\sA-Za-z0-9~]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+", re.ASCII)


_ASCII_TRANS = str.maketrans({"~": "!", "@": "!"})


def _category(c):
    if c.isascii():
        return "!" if c in "~@" else c
    return {"L": "~", "M": "@", "N": "0"}.get(unicodedata.category(c)[0], "\t" if c.isspace() else "!")


class NemoChonkTokenizer(Tokenizer):
    def __init__(self, meta):
        p = {k.removeprefix("tokenizer.ggml."): v for k, v in meta.items() if k.startswith("tokenizer.ggml.")}
        check(meta.get("general.architecture") == "nemochonk" and p.get("model") == "gpt2" and
              p.get("pre") == "tekken-num3" and p.get("add_bos_token") is True and
              p.get("add_eos_token") is False and p.get("bos_token_id") == BOS and
              p.get("eos_token_id") == EOS and p.get("unknown_token_id") == 0 and
              p.get("padding_token_id") == 11 and len(p["tokens"]) == 262144 and
              len(p["merges"]) == 532391, "NemoChonk vocabulary")
        check(sha256(meta.get("tokenizer.chat_template", "").encode()).hexdigest() == TEMPLATE,
              "unsupported NemoChonk template")
        markers = {0: "<unk>", BOS: "<s>", EOS: "</s>", INST: "[INST]", END_INST: "[/INST]",
                   AVAIL_TOOLS: "[AVAILABLE_TOOLS]", END_AVAIL_TOOLS: "[/AVAILABLE_TOOLS]",
                   TOOL_RESULTS: "[TOOL_RESULTS]", END_TOOL_RESULTS: "[/TOOL_RESULTS]",
                   TOOL_CALLS: "[TOOL_CALLS]", 11: "<pad>",
                   SYSTEM: "[SYSTEM_PROMPT]", END_SYSTEM: "[/SYSTEM_PROMPT]",
                   ARGS: "[ARGS]", THINK: "[THINK]", END_THINK: "[/THINK]",
                   SETTINGS: "[MODEL_SETTINGS]", END_SETTINGS: "[/MODEL_SETTINGS]"}
        check(all(p["tokens"][i] == name for i, name in markers.items()) and
              all(t == (3 if i < FIRST_TEXT else 1) for i, t in enumerate(p["token_type"])),
              "NemoChonk controls")
        self.bos = BOS
        self.whole = True
        self._vocabulary(p)

    def _matches(self, part):
        if part.isascii():
            return PIECES.finditer(part.translate(_ASCII_TRANS))
        return PIECES.finditer("".join(map(_category, part)))

    def render(self, messages, effort="high", *, tools=None, json_schema=None, continue_final=False):
        """Render validated chat and tool history matching the pinned GGUF chat template."""
        check(effort in ("low", "high", "max"), "NemoChonk reasoning_effort must be low, high or max")
        check(isinstance(messages, list) and messages, "expected chat messages")
        if continue_final:
            check(messages[-1]["role"] == "assistant", "continue_final_message requires final assistant message")
        normalized = []
        for m in messages:
            role = "system" if m["role"] == "developer" else m["role"]
            normalized.append(m | {"role": role})
        ids = [BOS]
        first_user = True
        calls = []
        groups = [(role, list(group_iter)) for role, group_iter in groupby(normalized, key=lambda m: m["role"])]
        for gi, (role, group) in enumerate(groups):
            is_last_group = gi == len(groups) - 1
            if role == "system":
                for message in group:
                    ids.extend((SYSTEM, *self.encode(message["content"], special=False), END_SYSTEM))
                continue
            if role == "user":
                if first_user:
                    first_user = False
                    if tools:
                        specs = [
                            json.dumps({
                                "type": "function",
                                "function": {
                                    "name": t["function"]["name"],
                                    "description": t["function"].get("description") or "",
                                    "parameters": t["function"].get("parameters") or {},
                                },
                            })
                            for t in tools
                        ]
                        body = "[" + ", ".join(specs) + "]"
                        ids.extend((AVAIL_TOOLS, *self.encode(body, special=False), END_AVAIL_TOOLS))
                    if json_schema is not None:
                        settings = json.dumps({"json_schema": json_schema, "reasoning_effort": effort})
                    else:
                        settings = json.dumps({"reasoning_effort": effort})
                    ids.extend((SETTINGS, *self.encode(settings, special=False), END_SETTINGS))
                ids.append(INST)
                content = "\n\n".join(m["content"] for m in group if m["content"])
                ids.extend(self.encode(content, special=False))
                ids.append(END_INST)
                continue
            if role == "assistant":
                calls = []
                has_text = False
                cont = continue_final and is_last_group
                any_reasoning = any(m.get("reasoning_content") for m in group)
                if cont and not any_reasoning:
                    ids.extend((THINK, END_THINK))
                for message in group:
                    reasoning = message.get("reasoning_content")
                    if reasoning:
                        ids.extend((THINK, *self.encode(reasoning, special=False), END_THINK))
                        has_text = False
                    text = message.get("content") or ""
                    if text:
                        if has_text:
                            ids.extend(self.encode("\n\n", special=False))
                        ids.extend(self.encode(text, special=False))
                        has_text = True
                    if message.get("tool_calls"):
                        calls.extend(message["tool_calls"])
                for call in calls:
                    fn = call["function"]
                    args = fn.get("arguments")
                    args_str = args if isinstance(args, str) else json.dumps(args or {})
                    ids.append(TOOL_CALLS)
                    ids.extend(self.encode(fn["name"], special=False))
                    ids.append(ARGS)
                    ids.extend(self.encode(args_str, special=False))
                if not cont:
                    ids.append(EOS)
                continue
            if role == "tool":
                call_ids = [c["id"] for c in calls if c.get("id")]
                ordered = []
                for cid in call_ids:
                    ordered.extend(r for r in group if r.get("tool_call_id") == cid)
                ordered.extend(r for r in group if not r.get("tool_call_id") or r["tool_call_id"] not in call_ids)
                for result in ordered:
                    ids.extend((TOOL_RESULTS, *self.encode(result["content"], special=False), END_TOOL_RESULTS))
                calls = []
                continue
            raise ValueError(f"Unsupported role: {role}")
        return ids

    def chat(self, messages, effort="high", *, extended=False, json_schema=None):
        check(effort in ("low", "high", "max"), "NemoChonk reasoning_effort must be low, high or max")
        roles = ("system", "developer", "user", "assistant") if extended else ("system", "user", "assistant")
        check(isinstance(messages, list) and messages and (extended or len(messages) <= 16),
              "expected text chat ending in a user message")
        normalized = []
        for m in messages:
            check(isinstance(m, dict), "expected text chat ending in a user message")
            fields = m.keys()
            if extended and "reasoning_content" in m:
                reasoning = m["reasoning_content"]
                check(m.get("role") == "assistant" and (reasoning is None or isinstance(reasoning, str)),
                      "expected assistant reasoning text or null")
                fields = fields - {"reasoning_content"}
            check(fields == {"role", "content"} and m["role"] in roles and isinstance(m["content"], str),
                  "expected text chat ending in a user message")
            item = {"role": "system" if m["role"] == "developer" else m["role"], "content": m["content"]}
            if extended and m.get("reasoning_content"):
                item["reasoning_content"] = m["reasoning_content"]
            normalized.append(item)
        check(normalized[-1]["role"] == "user", "expected text chat ending in a user message")
        return self.render(normalized, effort=effort, json_schema=json_schema)

    def public(self, ids):
        """Decode generated IDs only. A limit inside a private prefix yields no public text."""
        visible = []
        thinking = False
        for pos, token in enumerate(ids):
            check(type(token) is int and 0 <= token < len(self.pieces), "invalid generated token")
            if token == EOS:
                check(pos == len(ids) - 1, "tokens after EOS")
            elif token == THINK and pos == 0:
                thinking = True
            elif token == END_THINK and thinking:
                thinking = False
            else:
                check(token >= FIRST_TEXT, "unexpected NemoChonk control")
                if not thinking:
                    visible.append(token)
        return self.decode(visible)
