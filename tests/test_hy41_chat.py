import unittest

from src.models.hy41.chat import (
    ARG_KEY_END,
    ARG_KEY_START,
    ARG_VALUE_END,
    ARG_VALUE_START,
    EOS,
    THINK_END,
    TOOL_CALL_END,
    TOOL_CALL_START,
    TOOL_CALLS_END,
    TOOL_CALLS_START,
    Hy41Tokenizer,
)


class _FakeTokenizer:
    _SPECIAL = {
        120000: "<｜hy_start:opensource｜>",
        120037: "<tool_response:opensource>",
    }
    _NON_SPECIAL = {
        10: "hello",
        11: " world",
        20: "search",
        21: "q",
        22: '"cats"',
        TOOL_CALL_START: "<tool_call:opensource>",
        TOOL_CALL_END: "</tool_call:opensource>",
        TOOL_CALLS_START: "<tool_calls:opensource>",
        TOOL_CALLS_END: "</tool_calls:opensource>",
        ARG_KEY_START: "<arg_key:opensource>",
        ARG_KEY_END: "</arg_key:opensource>",
        ARG_VALUE_START: "<arg_value:opensource>",
        ARG_VALUE_END: "</arg_value:opensource>",
    }

    def decode(self, ids, *, skip_special_tokens=False):
        out = []
        for tid in ids:
            if tid in self._SPECIAL:
                if not skip_special_tokens:
                    out.append(self._SPECIAL[tid])
            else:
                out.append(self._NON_SPECIAL.get(tid, ""))
        return "".join(out)


def _make_tok():
    tok = object.__new__(Hy41Tokenizer)
    tok._tok = _FakeTokenizer()
    return tok


class Hy41ChatDeltaTests(unittest.TestCase):
    def test_stray_tool_and_special_tokens_suppressed_outside_tools(self):
        tok = _make_tok()
        stream = [
            THINK_END,
            10,
            TOOL_CALL_END,
            TOOL_CALLS_END,
            ARG_KEY_START,
            ARG_KEY_END,
            ARG_VALUE_START,
            ARG_VALUE_END,
            120037,
            11,
            EOS,
        ]
        deltas = list(tok.iter_deltas(stream, start_in_think=True))
        self.assertEqual(len(deltas), len(stream))
        content = "".join(d.content for d in deltas)
        self.assertEqual(content, "hello world")
        self.assertTrue(deltas[-1].stop)

    def test_valid_tool_call_still_parses_inside_tools(self):
        tok = _make_tok()
        stream = [
            THINK_END,
            TOOL_CALLS_START,
            TOOL_CALL_START,
            20,
            ARG_KEY_START,
            21,
            ARG_KEY_END,
            ARG_VALUE_START,
            22,
            ARG_VALUE_END,
            TOOL_CALL_END,
            TOOL_CALLS_END,
            EOS,
        ]
        deltas = list(tok.iter_deltas(stream, start_in_think=True))
        self.assertEqual(len(deltas), len(stream))
        calls = [d.call for d in deltas if d.call is not None]
        self.assertEqual(calls, [("search", '{"q": "cats"}')])
        self.assertEqual("".join(d.content for d in deltas), "")


if __name__ == "__main__":
    unittest.main()
