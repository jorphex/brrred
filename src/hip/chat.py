"""Text-only Swift Qwen4 chat for the pinned GGUF template."""

from hashlib import sha256

from src.core.gguf import check
from src.core.tokens import Tokenizer

TEMPLATE = "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78"
END = (248044, 248046, 248063, 248064, 248065)


class SwiftTokenizer(Tokenizer):
    max_bytes = 65536

    def __init__(self, meta):
        super().__init__(meta)
        check(self.whole and len(self.ids) == 248320 and self.eos == 248046, "Swift vocabulary")
        markers = ("<|endoftext|>", "<|im_end|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
                   "<|im_start|>", "<think>", "</think>")
        check(all(self.ids.get(marker) == token and marker in self.special
                  for marker, token in zip(markers, (*END, 248045, 248068, 248069), strict=True)),
              "Swift control tokens")
        self.template = sha256(meta.get("tokenizer.chat_template", "").encode()).hexdigest()

    def chat(self, messages, *, thinking=False):
        return self.chat_effort(messages, "high" if thinking else "off")

    def chat_effort(self, messages, effort):
        check(effort in ("off", "low", "high", "xhigh"), "Swift reasoning_effort must be off, low, high or xhigh")
        check(self.template == TEMPLATE, "unsupported Swift chat template")
        check(isinstance(messages, list) and 0 < len(messages) <= 16, "Swift messages")
        ids = self.encode(f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n")
        for entry in messages:
            check(isinstance(entry, dict) and entry.keys() == {"role", "content"}
                  and entry["role"] in ("system", "developer", "user", "assistant")
                  and isinstance(entry["content"], str), "expected role and text content")
            role = "system" if entry["role"] == "developer" else entry["role"]
            content = entry["content"]
            ids.extend(self.encode(f"<|im_start|>{role}\n"))
            if role == "assistant":
                ids.extend(self.encode("<think></think>"))
                content = content.strip()
            # Do not let message contents create template control tokens.
            ids.extend(self.encode(content, special=False))
            ids.extend(self.encode("<|im_end|>\n"))
        ids.extend(self.encode("<|im_start|>assistant\n<think>"))
        if effort == "off":
            ids.append(self.ids["</think>"])
        return ids
