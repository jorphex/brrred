"""Pinned Glimmer byte BPE and chat rendering."""

from datetime import date
from functools import cached_property
import re
import unicodedata

from src.core.gguf import check
from src.core.tokens import Tokenizer

CHAT_CONTEXT = 32768
CHAT_BYTES = 262144
WIDE_CONTEXT = 262144
WIDE_BYTES = 2097152
BOS = 200000
END = (200001, 200007, 200008)
# f78cebff8 uses ASCII case exclusions. Non-ASCII letters and marks can
# participate on either side of the case boundary. Only marks can prefix it.
WORD = r"[^\r\nA-Za-z0-9~]?(?:[A-Z~@]*[a-z~@]+|[A-Z~@]+[a-z~@]*)(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
PIECES = re.compile(WORD + r"|[0-9]{1,3}| ?[^\sA-Za-z0-9~]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+", re.ASCII)


def _category(c):
    if c.isascii():
        return "!" if c in "~@" else c
    return {"L": "~", "M": "@", "N": "0"}.get(unicodedata.category(c)[0], "\t" if c.isspace() else "!")


class GlimmerTokenizer(Tokenizer):
    max_bytes = CHAT_BYTES

    def __init__(self, meta):
        fields = {k.removeprefix("tokenizer.ggml."): v for k, v in meta.items() if k.startswith("tokenizer.ggml.")}
        check(fields["pre"] == "inkling2" and fields["model"] == "gpt2" and fields["bos_token_id"] == BOS and
              fields["eos_token_id"] == END[0] and fields["eot_token_id"] == END[2], "Glimmer vocabulary")
        self.whole = True
        self._vocabulary(fields)
        check(len(self.pieces) == 202048 and self.ids.get("<|eom|>") == END[1], "Glimmer markers")
        self.template = meta["tokenizer.chat_template"]

    def _matches(self, part):
        return PIECES.finditer("".join(map(_category, part)))

    def chat(self, messages, effort="medium", today=None):
        check(isinstance(messages, list) and messages and
              all(isinstance(m, dict) and m.keys() == {"role", "content"} and
                  m["role"] in ("system", "developer", "user", "assistant") and
                  isinstance(m["content"], str) for m in messages) and messages[-1]["role"] == "user",
              "expected text chat ending in a user message")
        return self.render(messages, effort, today)

    @cached_property
    def _compiled_template(self):
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        # The pinned template's generation tags delimit training masks only.
        source = self.template.replace("{%- generation %}", "{%- if true %}").replace(
            "{%- endgeneration %}", "{%- endif %}")
        return ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(source)

    def render(self, messages, effort, today=None, *, tools=None, continue_final=False):
        check(effort in ("low", "medium", "high", "xhigh"), "Glimmer reasoning effort")

        def reject(message):
            raise ValueError(message)

        text = self._compiled_template.render(
            messages=messages, reasoning_effort=effort, current_date=(today or date.today()).isoformat(),
            tools=tools, add_generation_prompt=not continue_final, bos_token="<|begin_of_text|>",
            raise_exception=reject)
        if continue_final:
            check(text.endswith("<|eot|>"), "Glimmer continue_final_message suffix")
            text = text[:-len("<|eot|>")]
        ids = self.encode(text)
        check(ids[0] == BOS, "Glimmer chat BOS")
        return ids
