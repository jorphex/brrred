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

    def test_tool_tag_inside_think_does_not_swallow_final_answer(self):
        tok = _make_tok()
        stream = [
            TOOL_CALL_START,
            20,
            THINK_END,
            10,
            11,
            EOS,
        ]
        deltas = list(tok.iter_deltas(stream, start_in_think=True))
        self.assertEqual(len(deltas), len(stream))
        self.assertEqual("".join(d.content for d in deltas), "hello world")
        self.assertEqual([d.call for d in deltas if d.call is not None], [])

    def test_standalone_tool_call_end_resumes_content(self):
        tok = _make_tok()
        stream = [
            THINK_END,
            TOOL_CALL_START,
            20,
            ARG_KEY_START,
            21,
            ARG_KEY_END,
            ARG_VALUE_START,
            22,
            ARG_VALUE_END,
            TOOL_CALL_END,
            10,
            EOS,
        ]
        deltas = list(tok.iter_deltas(stream, start_in_think=True))
        self.assertEqual(len(deltas), len(stream))
        self.assertEqual([d.call for d in deltas if d.call is not None], [("search", '{"q": "cats"}')])
        self.assertEqual("".join(d.content for d in deltas), "hello")

    def test_hy41_vision_rejects_local_paths_and_clamps_extreme_aspect(self):
        from src.models.glimmer.vision import _load_pil
        from src.models.hy41.vision import smart_resize

        with self.assertRaises(ValueError):
            _load_pil("/etc/passwd")
        with self.assertRaises(ValueError):
            _load_pil("file:///etc/passwd")
        h, w = smart_resize(4096, 32, max_pixels=65536)
        self.assertLessEqual(h * w, 65536)
        self.assertEqual((h % 32, w % 32), (0, 0))

    def test_hy41_prepare_validation_no_think_and_seed_zero(self):
        from src.chat_model import ChatModel

        class _StubTok(Hy41Tokenizer):
            def __init__(self):
                self._tok = _FakeTokenizer()

            def encode_chat(self, messages, *, tools=None, reasoning_effort="high", continue_final=False):
                self.last_effort = reasoning_effort
                self.last_msgs = messages
                return [1, 2, 3]

        m = object.__new__(ChatModel)
        m.family = "hy41"
        m.production = True
        m.max_output_tokens = 128
        m.hy41_context = 262144
        m.depth = 5
        m.has_vision = True
        m.tokenizer = _StubTok()

        req = m.prepare({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "no_think",
            "seed": 0,
            "temperature": 0.0,
        })
        self.assertEqual(m.tokenizer.last_effort, "no_think")
        self.assertFalse(req.thinking)
        self.assertEqual(req.row["seed"], 0)
        self.assertTrue(req.row["has_seed"])

        for bad in (
            {"messages": [{"role": "user", "content": "hi"}], "repetition_penalty": 0.0},
            {"messages": [{"role": "user", "content": "hi"}], "temperature": float("nan")},
            {"messages": [{"role": "user", "content": "hi"}], "continue_final_message": "false"},
        ):
            with self.assertRaises(ValueError):
                m.prepare(bad)


class Hy41SessionTelemetryTests(unittest.TestCase):
    def test_concurrent_early_close_drains_done_telemetry(self):
        import io
        import threading
        from types import SimpleNamespace
        from src.serve import _Hy41Resident

        sess = _Hy41Resident("/bin/true", "/tmp", max_concurrent=4)
        sess.ready = True

        class _FakeStdin(io.StringIO):
            def write(self, s):
                super().write(s)
                if s.startswith("REQ "):
                    rid = int(s.split()[1])
                    q = sess._queues[rid]
                    q.put(("TOK", "10"))
                    q.put(("TOK", "11"))
                elif s.startswith("CANCEL "):
                    rid = int(s.split()[1])
                    q = sess._queues[rid]
                    q.put(("DONE", "100 64 2 cancel 1042.5 118.3"))
                return len(s)

        sess.proc = SimpleNamespace(stdin=_FakeStdin(), poll=lambda: None)
        sess._ensure_started = lambda: None
        req = SimpleNamespace(ids=[1, 2, 3], limit=32, images=[], row={})

        gen = sess.tokens(req)
        self.assertEqual(next(gen), 10)
        gen.close()  # simulates stop-sequence or non-parallel tool-call early close

        st = sess.request_status()
        self.assertEqual(st["cached_tokens"], 64)
        self.assertAlmostEqual(st["pp"], 1042.5)
        self.assertAlmostEqual(st["tg"], 118.3)

        # Verify another thread's _parse_done does not clobber this thread's request_status
        other_done = threading.Thread(target=sess._parse_done, args=("DONE 50 0 1 stop 900.0 0.0",))
        other_done.start()
        other_done.join()
        self.assertAlmostEqual(sess.request_status()["tg"], 118.3)
        self.assertAlmostEqual(sess.status()["tg"], 0.0)



if __name__ == "__main__":
    unittest.main()
