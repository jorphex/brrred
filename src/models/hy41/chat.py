"""HY4.1 Flash chat template, tokenizer, and streaming think/tool-call parser."""

from __future__ import annotations

import json
from pathlib import Path
import re

from src.models.glimmer.channels import Delta

BOS = 120000
EOS = 120025
THINK_START = 120029
THINK_END = 120030
TOOL_CALL_START = 120033
TOOL_CALL_END = 120034
TOOL_CALLS_START = 120035
TOOL_CALLS_END = 120036
ARG_KEY_START = 120040
ARG_KEY_END = 120041
ARG_VALUE_START = 120042
ARG_VALUE_END = 120043
_STRAY_TOOL_CONTROL_IDS = frozenset(
    {
        120031,
        120032,
        TOOL_CALL_END,
        TOOL_CALLS_END,
        ARG_KEY_START,
        ARG_KEY_END,
        ARG_VALUE_START,
        ARG_VALUE_END,
    }
)

_TOOL_CALL_RE = re.compile(
    r"<tool_call:opensource>\s*([^<\s]+)(.*?)</tool_call:opensource>",
    re.DOTALL,
)
_ARG_RE = re.compile(
    r"<arg_key:opensource>(.*?)</arg_key:opensource>\s*<arg_value:opensource>(.*?)</arg_value:opensource>",
    re.DOTALL,
)


def parse_hy41_tool_calls(raw: str) -> list[tuple[str, str]]:
    """Parse HY4.1 <tool_call:opensource> blocks into [(name, json_args), ...]."""
    calls: list[tuple[str, str]] = []
    for m in _TOOL_CALL_RE.finditer(raw):
        name = m.group(1).strip()
        body = m.group(2)
        args: dict = {}
        for am in _ARG_RE.finditer(body):
            key = am.group(1).strip()
            val_s = am.group(2)
            try:
                args[key] = json.loads(val_s)
            except Exception:
                args[key] = val_s
        calls.append((name, json.dumps(args, ensure_ascii=False)))
    return calls


class Hy41Tokenizer:
    """Tokenizer and official Jinja2 chat template wrapper for HY4.1 Flash."""

    bos = BOS

    def __init__(self, model_dir: Path):
        import jinja2
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir)
        self._tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        env = jinja2.Environment(
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=False,
            extensions=["jinja2.ext.loopcontrols"],
        )
        env.globals["raise_exception"] = self._raise_exception
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=kw.get("ensure_ascii", False))
        self._tpl = env.from_string((self.model_dir / "chat_template.jinja").read_text(encoding="utf-8"))

    @staticmethod
    def _raise_exception(msg: str):
        raise ValueError(msg)

    def encode(self, text: str, *, special: bool = False) -> list[int]:
        return self._tok.encode(text, add_special_tokens=special).ids

    def decode(self, ids: list[int]) -> bytes:
        return self._tok.decode(ids, skip_special_tokens=False).encode("utf-8", errors="replace")

    def encode_chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        reasoning_effort: str = "high",
        continue_final: bool = False,
    ) -> list[int]:
        effort = "no_think" if reasoning_effort in ("none", "off", "no_think", "low") else "high"
        norm_msgs = []
        for m in messages:
            role = "system" if m["role"] == "developer" else m["role"]
            item = dict(m)
            item["role"] = role
            if role == "assistant" and item.get("tool_calls"):
                raw_calls = item["tool_calls"]
                if not isinstance(raw_calls, list):
                    raise ValueError("tool_calls must be a list")
                fixed_calls = []
                for tc in raw_calls:
                    if not isinstance(tc, dict):
                        raise ValueError("expected tool_call object")
                    fn_raw = tc.get("function", tc)
                    if not isinstance(fn_raw, dict):
                        raise ValueError("expected tool_call function object")
                    fn = dict(fn_raw)
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}
                    fn["arguments"] = args if isinstance(args, dict) else {}
                    tc_id = tc.get("id") or tc.get("tool_call_id") or ""
                    fixed_calls.append({"id": tc_id, "tool_call_id": tc_id, "function": fn})
                item["tool_calls"] = fixed_calls
            norm_msgs.append(item)
        prompt = self._tpl.render(
            messages=norm_msgs,
            tools=tools or None,
            add_generation_prompt=not continue_final,
            raw_last_assistant=continue_final,
            reasoning_effort=effort,
        )
        return self._tok.encode(prompt, add_special_tokens=False).ids

    def decode_ids(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=False)

    def iter_deltas(self, token_ids, *, start_in_think: bool = True):
        """Yield exactly one Delta per generated token ID for src.chat_api._generate."""
        in_think = start_in_think
        in_tools = False
        in_tools_block = False
        tool_buf: list[int] = []
        pending_ids: list[int] = []
        emitted_text = ""

        def _take_delta(*, reset_window: bool = False) -> str:
            nonlocal emitted_text, pending_ids
            if not pending_ids:
                return ""
            full = self._tok.decode(pending_ids, skip_special_tokens=True)
            if full.endswith("\ufffd") and not reset_window:
                return ""
            delta = full[len(emitted_text):]
            if reset_window:
                pending_ids = []
                emitted_text = ""
            else:
                # Keep only the last token as decoder anchor -> O(1) per token instead of O(N^2).
                last_id = pending_ids[-1]
                anchor = self._tok.decode([last_id], skip_special_tokens=True)
                if anchor.endswith("\ufffd"):
                    pending_ids = []
                    emitted_text = ""
                else:
                    pending_ids = [last_id]
                    emitted_text = anchor
            return delta

        def _fmt_lp(lp_entries):
            if not lp_entries:
                return None
            tok_id, tok_lp = lp_entries[0]
            tok_str = self._tok.decode([tok_id], skip_special_tokens=False)
            top = []
            for alt_id, alt_lp in lp_entries[1:]:
                alt_s = self._tok.decode([alt_id], skip_special_tokens=False)
                top.append({"token": alt_s, "logprob": float(alt_lp), "bytes": list(alt_s.encode("utf-8"))})
            return {"token": tok_str, "logprob": float(tok_lp), "bytes": list(tok_str.encode("utf-8")), "top_logprobs": top}

        for raw_item in token_ids:
            if isinstance(raw_item, tuple):
                tid, lp_entries = raw_item
            else:
                tid, lp_entries = raw_item, None
            if tid == EOS:
                rem = _take_delta(reset_window=True)
                if in_tools and tool_buf:
                    calls = parse_hy41_tool_calls(self._tok.decode(tool_buf, skip_special_tokens=False))
                    tool_buf.clear()
                    if calls:
                        yield Delta(call=calls[-1], stop=True)
                        return
                if rem:
                    yield Delta(reasoning_content=rem, reasoning=True, stop=True) if in_think else Delta(content=rem, stop=True)
                else:
                    yield Delta(stop=True)
                return
            if tid == THINK_START:
                rem = _take_delta(reset_window=True)
                prev_think = in_think
                in_think = True
                in_tools = False
                in_tools_block = False
                tool_buf.clear()
                yield Delta(reasoning_content=rem, reasoning=True) if (rem and prev_think) else Delta(content=rem, reasoning=True)
                continue
            if tid == THINK_END:
                rem = _take_delta(reset_window=True)
                prev_think = in_think
                in_think = False
                in_tools = False
                in_tools_block = False
                tool_buf.clear()
                if rem:
                    yield Delta(reasoning_content=rem, reasoning=True) if prev_think else Delta(content=rem)
                else:
                    yield Delta(reasoning=prev_think)
                continue
            if not in_think and tid in (TOOL_CALLS_START, TOOL_CALL_START):
                rem = _take_delta(reset_window=True)
                in_tools = True
                if tid == TOOL_CALLS_START:
                    in_tools_block = True
                tool_buf.append(tid)
                yield Delta(content=rem)
                continue
            if in_tools:
                if tid == TOOL_CALLS_END:
                    in_tools = False
                    in_tools_block = False
                    yield Delta()
                    continue
                tool_buf.append(tid)
                if tid == TOOL_CALL_END:
                    calls = parse_hy41_tool_calls(self._tok.decode(tool_buf, skip_special_tokens=False))
                    tool_buf.clear()
                    if not in_tools_block:
                        in_tools = False
                    if calls:
                        yield Delta(call=calls[-1])
                        continue
                yield Delta()
                continue
            if tid in _STRAY_TOOL_CONTROL_IDS:
                rem = _take_delta(reset_window=True)
                if rem:
                    yield Delta(reasoning_content=rem, reasoning=True) if in_think else Delta(content=rem)
                else:
                    yield Delta(reasoning=in_think)
                continue
            pending_ids.append(tid)
            delta = _take_delta()
            if in_think:
                yield Delta(reasoning_content=delta, reasoning=True)
            else:
                yield Delta(content=delta, logprob=_fmt_lp(lp_entries))
