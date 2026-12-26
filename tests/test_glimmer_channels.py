"""CPU contracts for streaming native Glimmer draws."""

import unittest

from src.models.glimmer.channels import Delta, deltas


START, MESSAGE = 200022, 200023
EOS, EOM, EOT = 200001, 200007, 200008
USER = [*b" to=user", MESSAGE]
SELF = [*b" to=self", MESSAGE]
TOOL = [*b" to=find", MESSAGE]
CALL = (b'<atem:function_calls>\n<atem:invoke name="find">\n'
        b'</atem:invoke>\n</atem:function_calls>')
SCHEMAS = {"find": {}}


class Bytes:
    decode = staticmethod(bytes)


class ChannelsTest(unittest.TestCase):
    def test_mixed_frames(self):
        ids = [*SELF, *"🎹".encode(), EOM, START, *b"assistant to=commentary", MESSAGE, 65, EOM,
               START, *b"assistant", *TOOL, *CALL, EOM,
               START, *b"assistant", *USER, *"é".encode(), EOM,
               START, *b"assistant", *TOOL, *CALL, EOT]
        out = list(deltas(Bytes(), ids, SCHEMAS, len(ids) + 3))
        self.assertEqual(len(out), len(ids))
        self.assertEqual("".join(d.content for d in out), "é")
        self.assertEqual("".join(d.reasoning_content for d in out), "🎹A")
        self.assertEqual(sum(d.reasoning for d in out), 5)
        self.assertEqual([(token, d.call) for token, d in zip(ids, out) if d.call],
                         [(EOM, ("find", "{}")), (EOT, ("find", "{}"))])
        self.assertEqual([d.stop for d in out], [False] * (len(ids) - 1) + [True])

    def test_streaming_and_literal_markers(self):
        text = b"<|eom|><|start|>assistant to=find<|message|>" + CALL
        ids = [*USER, *text, EOS]
        source = iter(ids)
        stream = deltas(Bytes(), source, SCHEMAS, len(ids))
        for _ in USER:
            self.assertEqual(next(stream), Delta())
        self.assertEqual(next(stream), Delta(content="<"))
        self.assertEqual(source.__length_hint__(), len(text))
        self.assertEqual(list(stream), [Delta(content=chr(b)) for b in text[1:]] + [Delta(stop=True)])

    def test_utf8_flush_at_boundary_and_limit(self):
        ids = [*SELF, 0xC3, EOM, START, *b"assistant", *USER, 0xA9, 0xC3]
        out = list(deltas(Bytes(), ids, None, len(ids)))
        self.assertEqual(out[len(SELF)], Delta(reasoning=True))
        self.assertEqual(out[len(SELF)+1], Delta(reasoning_content="�"))
        self.assertEqual(out[-2:], [Delta(content="�")] * 2)
        self.assertEqual(list(deltas(Bytes(), [*USER, 0xC3, EOS], None, 30))[-1], Delta(content="�", stop=True))

    def test_truncation_never_authorizes_unfinished_call(self):
        ids = [*TOOL, *CALL, EOT]
        for n in range(1, len(ids)):
            self.assertEqual(list(deltas(Bytes(), ids[:n], SCHEMAS, n)), [Delta()] * n)
        self.assertEqual(list(deltas(Bytes(), ids, SCHEMAS, len(ids)))[-1], Delta(call=("find", "{}"), stop=True))
        with self.assertRaises(ValueError):
            list(deltas(Bytes(), [*TOOL, *CALL[:-1], EOT], SCHEMAS, len(ids)))
        # Lenient production streaming recovers literal ATEM tags in parameter values and passes malformed calls safely.
        code_schemas = {"find": {"properties": {"code": {"type": "string"}}}}
        atem_call = (b'<atem:function_calls>\n<atem:invoke name="find">\n'
                     b'<atem:parameter name="code">check("<atem:" not in s and "</atem:parameter>" not in s)</atem:parameter>\n'
                     b'</atem:invoke>\n</atem:function_calls>')
        recovered = list(deltas(Bytes(), [*TOOL, *atem_call, EOT], code_schemas, len(TOOL) + len(atem_call) + 1, lenient=True))
        self.assertEqual(recovered[-1].call,
                         ("find", '{"code":"check(\\"<atem:\\" not in s and \\"</atem:parameter>\\" not in s)"}'))
        malformed = list(deltas(Bytes(), [*TOOL, *CALL[:-1], EOT], SCHEMAS, len(ids), lenient=True))
        self.assertEqual(malformed[-1].call, ("find", CALL[:-1].decode()))
        self.assertTrue(malformed[-1].stop)
        # continue_final starts directly in user channel and attaches OpenAI logprobs per content token.
        cf_stream = [(65, ((65, -0.1), (65, -0.1), (66, -2.3))), (EOT, ((EOT, -0.01), (EOT, -0.01), (65, -4.0)))]
        cf_out = list(deltas(Bytes(), cf_stream, None, 10, continue_final=True))
        self.assertEqual(cf_out[0].content, "A")
        self.assertEqual(cf_out[0].logprob, {"token": "A", "logprob": -0.1, "bytes": [65],
                                             "top_logprobs": [{"token": "A", "logprob": -0.1, "bytes": [65]},
                                                              {"token": "B", "logprob": -2.3, "bytes": [66]}]})
        self.assertIsNone(cf_out[1].logprob)
        self.assertTrue(cf_out[1].stop)
        # Lenient streaming handles unknown tool recipients without crashing (tool call when tools exist, text when not).
        unk_call = (b'<atem:function_calls>\n<atem:invoke name="bogus">\n'
                    b'<atem:parameter name="q">hi</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        unk_ids = [*b" to=bogus", MESSAGE, *unk_call, EOT]
        unk_out = list(deltas(Bytes(), unk_ids, SCHEMAS, len(unk_ids), lenient=True))
        self.assertEqual(unk_out[-1].call, ("bogus", '{"q":"hi"}'))
        no_tools_ids = [*b" to=bogus", MESSAGE, *b"hello", EOT]
        no_tools_out = list(deltas(Bytes(), no_tools_ids, None, len(no_tools_ids), lenient=True))
        self.assertEqual("".join(d.content for d in no_tools_out), "hello")
        self.assertTrue(no_tools_out[-1].stop)
        # Lenient streaming also recovers from stray control markers or missing start tokens without raising 500.
        stray = [*USER, 65, START, 66, EOT]
        stray_out = list(deltas(Bytes(), stray, None, len(stray), lenient=True))
        self.assertEqual("".join(d.content for d in stray_out), "AB")
        missing_start = [*SELF, 65, EOM, 66, EOT]
        ms_out = list(deltas(Bytes(), missing_start, None, len(missing_start), lenient=True))
        self.assertEqual("".join(d.content for d in ms_out), "B")

    def test_invalid_frames(self):
        for ids in ([START], [MESSAGE], [EOM], [*b" to=", EOT], [*b" to=unknown", MESSAGE],
                    [*SELF, START], [*USER, MESSAGE], [*TOOL, 200000], [*SELF, EOM, *USER],
                    [*SELF, EOM, START, *USER], [*SELF, EOM, START, START]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                list(deltas(Bytes(), ids, SCHEMAS, len(ids)))
        with self.assertRaises(ValueError):
            list(deltas(Bytes(), TOOL, None, len(TOOL)))

    def test_native_contract(self):
        for limit in (0, -1, True, 262144):
            with self.assertRaises(ValueError):
                list(deltas(Bytes(), [EOS], None, limit))
        for ids in ([], [65], [EOS, None], [EOT, 65], [65, 66, 67], [-1], [202048], [True]):
            with self.subTest(ids=ids), self.assertRaises(RuntimeError):
                list(deltas(Bytes(), ids, None, 2))
        self.assertEqual(list(deltas(Bytes(), [EOS], None, 2)), [Delta(stop=True)])

    def test_native_failure_precedes_terminal_call(self):
        def source():
            yield from TOOL
            yield from CALL
            yield EOT
            raise RuntimeError("native failure")

        with self.assertRaisesRegex(RuntimeError, "native failure"):
            for d in deltas(Bytes(), source(), SCHEMAS, 256):
                self.assertIsNone(d.call)

    def test_closes_native_on_error_or_abandonment(self):
        closed = []

        def source():
            try:
                yield from SELF
                yield START
            finally:
                closed.append(True)

        native = source()
        stream = deltas(Bytes(), native, None, 100)
        next(stream)
        stream.close()
        self.assertEqual(len(closed), 1)
        native = source()
        with self.assertRaises(ValueError):
            list(deltas(Bytes(), native, None, 100))
        self.assertEqual(len(closed), 2)
