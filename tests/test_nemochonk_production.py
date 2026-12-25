from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.chat_model import ChatModel, ChatRequest
from src.models.glimmer.channels import Delta
from src.models.glimmer.frames import BLOCK, LENGTH, NEMO_TILE, NemoChonkProgress, decode_nemochonk, encode
from src.models.nemochonk.chat import ARGS, END_THINK, EOS, FIRST_TEXT, THINK, TOOL_CALLS
from src.serve import SupervisedModel


class _FakeNemoTokenizer:
    def chat(self, messages, effort="high", *, extended=False, json_schema=None):
        assert extended
        assert effort in ("low", "high", "max")
        self.last_schema = json_schema
        return [1, 36, 1000, 37, 3, 1001, 4]

    def render(self, messages, effort="high", *, tools=None, json_schema=None):
        assert effort in ("low", "high", "max")
        self.last_schema = json_schema
        return [1, 5, 1000, 6, 36, 1000, 37, 3, 1001, 4] if tools else [1, 36, 1000, 37, 3, 1001, 4]

    def decode(self, ids):
        table = {
            1000: b"plan",
            1001: b" ",
            1002: b"42",
            1003: b"read_file",
            1004: b'{"path":"a.py"}',
            1005: b'{"path":"b.py"}',
        }
        return b"".join(table.get(i, b"?") for i in ids)


class NemoChonkProductionTest(unittest.TestCase):
    def test_frames_roundtrip_and_validation(self):
        greedy = ChatRequest([1, 3, 1000, 4], 64, {"ids": [1, 3, 1000, 4], "limit": 64, "depth": 1}, True)
        wire = encode(greedy, "nemochonk")
        prompt = decode_nemochonk(wire, 16384)
        self.assertEqual(prompt.ids, (1, 3, 1000, 4))
        self.assertEqual(prompt.limit, 64)
        self.assertEqual(prompt.depth, 1)

        sampled = ChatRequest(
            [1, 3, 1000, 4],
            32,
            {"ids": [1, 3, 1000, 4], "limit": 32, "seed": 7, "temperature": 0.8, "top_p": 0.9, "top_k": 40, "depth": 1},
            True,
        )
        prompt = decode_nemochonk(encode(sampled, "nemochonk"), 16384)
        self.assertEqual(prompt.depth, 1)

        bad_depth = ChatRequest(
            [1, 3, 1000, 4],
            32,
            {"ids": [1, 3, 1000, 4], "limit": 32, "seed": 7, "temperature": 0.8, "top_p": 0.9, "top_k": 40, "depth": 2},
            True,
        )
        with self.assertRaises(ValueError):
            encode(bad_depth, "nemochonk")

    def test_progress_tiling_and_mtp(self):
        ids = tuple([1000] * (NEMO_TILE + 5))
        req = ChatRequest(list(ids), 4, {"ids": list(ids), "limit": 4, "depth": 1}, True)
        prompt = decode_nemochonk(encode(req, "nemochonk"), 16384)
        progress = NemoChonkProgress(prompt)
        self.assertEqual(progress.cached, 0)
        self.assertEqual(progress.accept(BLOCK.pack(b"P", NEMO_TILE, 1_000_000)), ())
        self.assertEqual(progress.accept(BLOCK.pack(b"P", 5, 500_000) + LENGTH.pack(THINK)), (THINK,))
        self.assertEqual(
            progress.accept(BLOCK.pack(b"D", 3, 200_000) + LENGTH.pack(FIRST_TEXT) + LENGTH.pack(EOS)),
            (FIRST_TEXT, EOS),
        )
        self.assertTrue(progress.done)

    def test_chat_model_prepare_and_streaming_deltas(self):
        model = ChatModel("nemochonk", _FakeNemoTokenizer(), depth=1)
        model.production = True
        model.max_output_tokens = 1024

        req = model.prepare({
            "messages": [
                {"role": "developer", "content": "Be brief."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello", "reasoning_content": "thought"},
                {"role": "user", "content": "2+2?"},
            ],
            "temperature": 0,
            "max_completion_tokens": 16,
        })
        self.assertEqual(req.row["depth"], 1)

        sampled = model.prepare({"messages": [{"role": "user", "content": "hi"}], "temperature": 1, "seed": 42})
        self.assertEqual(sampled.row["depth"], 1)

        stream = list(model.pieces(req, [THINK, 1000, END_THINK, 1002, EOS]))
        self.assertEqual(
            stream,
            [
                Delta(),
                Delta(reasoning_content="plan", reasoning=True),
                Delta(reasoning_content=""),
                Delta(content="42"),
                Delta(content="", stop=True),
            ],
        )

    def test_nemochonk_tool_calls_streaming_and_cutoff(self):
        model = ChatModel("nemochonk", _FakeNemoTokenizer(), depth=1)
        model.production = True
        model.max_output_tokens = 1024
        tools = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
        }]
        req = model.prepare({
            "messages": [{"role": "user", "content": "Read a.py and b.py"}],
            "tools": tools,
            "temperature": 0,
            "max_completion_tokens": 16,
        })
        self.assertIn("read_file", req.schemas)
        # Parallel tool calls after reasoning
        tokens = [THINK, 1000, END_THINK, TOOL_CALLS, 1003, ARGS, 1004, TOOL_CALLS, 1003, ARGS, 1005, EOS]
        deltas = list(model.pieces(req, tokens))
        calls = [d.call for d in deltas if d.call is not None]
        self.assertEqual(calls, [
            ("read_file", '{"path":"a.py"}'),
            ("read_file", '{"path":"b.py"}'),
        ])
        self.assertTrue(deltas[-1].stop)

        # Length cutoff mid-tool-call flushes raw partial arguments with stop=False (never fabricates "{}")
        short = model.prepare({
            "messages": [{"role": "user", "content": "Read a.py"}],
            "tools": tools,
            "temperature": 0,
            "max_completion_tokens": 3,
        })
        partial = list(model.pieces(short, [TOOL_CALLS, 1003, ARGS]))
        self.assertEqual(partial[-1], Delta(call=("read_file", ""), stop=False))
        self.assertTrue(all(not d.stop for d in partial))

        short_raw = model.prepare({
            "messages": [{"role": "user", "content": "Read a.py"}],
            "tools": tools,
            "temperature": 0,
            "max_completion_tokens": 4,
        })
        partial_raw = list(model.pieces(short_raw, [TOOL_CALLS, 1003, ARGS, 1000]))
        self.assertEqual(partial_raw[-1], Delta(call=("read_file", "plan"), stop=False))
        self.assertTrue(all(not d.stop for d in partial_raw))

    def test_progress_cache_anchor_generated_checkpoints_and_slots(self):
        p1 = decode_nemochonk(encode(ChatRequest([1000] * 5000, 16, {"ids": [1000] * 5000, "limit": 16, "depth": 1}, True), "nemochonk"), 16384)
        # 1. Exact prompt anchor hit
        p2 = decode_nemochonk(encode(ChatRequest([1000] * 5000 + [1001, 1002], 16, {"ids": [1000] * 5000 + [1001, 1002], "limit": 16, "depth": 1}, True), "nemochonk"), 16384)
        st = NemoChonkProgress(p2, p1, checkpoint_step=4096, slots=2)
        self.assertEqual(st.cached, 5000)

        # 2. Generated-suffix hit (reuses prompt + generated[:-1])
        p2_gen = decode_nemochonk(encode(ChatRequest([1000] * 5000 + [1001, 1002, 2, 1003], 16, {"ids": [1000] * 5000 + [1001, 1002, 2, 1003], "limit": 16, "depth": 1}, True), "nemochonk"), 16384)
        st_gen = NemoChonkProgress(p2_gen, p1, prev_generated=(1001, 1002, 2))
        self.assertEqual(st_gen.cached, 5002)

        # 3. Edit after checkpoint 4096 hits checkpoint 4096
        edited = [1000] * 4500 + [1005] * 600
        p3 = decode_nemochonk(encode(ChatRequest(edited, 16, {"ids": edited, "limit": 16, "depth": 1}, True), "nemochonk"), 16384)
        st_cp = NemoChonkProgress(p3, p1, checkpoint_step=4096, slots=1)
        self.assertEqual(st_cp.cached, 4096)

        # 4. Unrelated conversation spills p1 into inactive slot, then returning hits inactive slot
        other = [1002] * 300
        p4 = decode_nemochonk(encode(ChatRequest(other, 16, {"ids": other, "limit": 16, "depth": 1}, True), "nemochonk"), 16384)
        st_spill = NemoChonkProgress(p4, p1, slots=2)
        self.assertEqual(st_spill.cached, 0)
        self.assertGreater(st_spill.spill_mib, 0)
        self.assertEqual(len(st_spill.inactive), 1)
        st_return = NemoChonkProgress(p2, p4, slots=2, inactive=st_spill.inactive)
        self.assertEqual(st_return.cached, 5000)
        self.assertEqual(st_return.inactive, (p4.ids,))

        # 5. GB-budgeted LRU pool holds >4 conversations within budget
        st_pool = NemoChonkProgress(p4, p1, cache_ram_gb=1)
        self.assertEqual(len(st_pool.inactive), 1)
        st_pool2 = NemoChonkProgress(p2, p4, inactive=st_pool.inactive, cache_ram_gb=1)
        self.assertEqual(st_pool2.cached, 5000)

        # 6. Inactive-slot mid-conversation edit restores from slot checkpoint 4096
        st_spill_cp = NemoChonkProgress(p4, p1, checkpoint_step=4096, cache_ram_gb=1)
        st_slot_cp = NemoChonkProgress(p3, p4, checkpoint_step=4096, inactive=st_spill_cp.inactive, cache_ram_gb=1)
        self.assertEqual(st_slot_cp.cached, 4096)

    def test_nemochonk_response_format_json_schema(self):
        tok = _FakeNemoTokenizer()
        model = ChatModel("nemochonk", tok, depth=1)
        model.production = True
        model.max_output_tokens = 1024

        schema = {"type": "object", "properties": {"sum": {"type": "integer"}}, "required": ["sum"]}
        model.prepare({
            "messages": [{"role": "user", "content": "2+2"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "math", "schema": schema}},
        })
        self.assertEqual(tok.last_schema, schema)

        model.prepare({"messages": [{"role": "user", "content": "2+2"}], "response_format": {"type": "json_object"}})
        self.assertEqual(tok.last_schema, {"type": "object"})

        model.prepare({"messages": [{"role": "user", "content": "2+2"}], "response_format": {"type": "text"}})
        self.assertIsNone(tok.last_schema)

        with self.assertRaises(ValueError):
            model.prepare({"messages": [{"role": "user", "content": "2+2"}], "response_format": {"type": "xml"}})

    def test_vram_bytes_parsing(self):
        from src.hip.ownership import _vram_bytes

        self.assertEqual(_vram_bytes("12 KiB"), 12 * 1024)
        self.assertEqual(_vram_bytes("10342 MiB"), 10342 << 20)
        self.assertEqual(_vram_bytes("10 GiB"), 10 << 30)
        with self.assertRaises(RuntimeError):
            _vram_bytes("10 TiB")

    def test_no_auth_and_any_model(self):
        from fastapi.testclient import TestClient
        from src.chat_api import create_app

        class _DummyModel(ChatModel):
            production = True
            max_output_tokens = 128

            def status(self):
                return {"ready": True, "cached_tokens": 2, "pp": 3500.5, "tg": 72.25}

            def generate(self, request, *, cancel=None):
                yield Delta(content="hi", stop=True)

        app = create_app(_DummyModel("nemochonk", _FakeNemoTokenizer(), depth=1), api_key=None, any_model=True)
        client = TestClient(app)
        self.assertEqual(client.get("/v1/models").status_code, 200)
        self.assertEqual(client.get("/v1/models/anything").json()["id"], "anything")
        # No Authorization header, no model field
        r1 = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["model"], "nemochonk-nano-95b-mxfp4")
        self.assertEqual(r1.json()["timings"]["prompt_per_second"], 3500.5)
        self.assertEqual(r1.json()["timings"]["predicted_per_second"], 72.25)
        self.assertEqual(r1.json()["timings"]["cache_n"], 2)
        # Arbitrary Authorization header + arbitrary model field
        r2 = client.post("/v1/chat/completions",
                         headers={"Authorization": "Bearer sk-anything"},
                         json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["model"], "gpt-4o")
        # Extra llama.cpp / OpenAI fields, strict tool schema, medium effort
        r3 = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}],
            "cache_prompt": True,
            "timings_per_token": True,
            "repeat_penalty": 1.0,
            "min_p": 0.05,
            "reasoning_effort": "medium",
            "stream_options": None,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "strict": True,
                    "parameters": {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1}}},
                },
            }],
        })
        self.assertEqual(r3.status_code, 200)

    def test_min_p_and_top_k_defaults_and_max_body(self):
        from src.models.glimmer.frames import MAX_BODY, NEMO_HEADER

        self.assertEqual(NEMO_HEADER.size, 33)
        model = ChatModel("nemochonk", _FakeNemoTokenizer(), depth=1)
        model.production = True
        model.max_output_tokens = 1024

        # Omitted, 0, or -1 top_k defaults to 64; min_p is preserved in frame
        for tk in (None, 0, -1):
            body = {"messages": [{"role": "user", "content": "hi"}], "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "seed": 7}
            if tk is not None:
                body["top_k"] = tk
            req = model.prepare(body)
            self.assertEqual(req.row["top_k"], 64)
            self.assertAlmostEqual(req.row["min_p"], 0.005, places=6)
            wire = encode(req, "nemochonk")
            self.assertEqual(decode_nemochonk(wire, 16384).depth, 1)

        # Out-of-range min_p is rejected
        for bad_min_p in (-0.1, 1.5, "0.05"):
            with self.assertRaises(ValueError):
                model.prepare({"messages": [{"role": "user", "content": "hi"}], "temperature": 1.0, "min_p": bad_min_p})

        # Full 262,143-token NemoChonk request fits MAX_BODY exactly
        max_ids = [1000] * 262143
        wire = encode(ChatRequest(max_ids, 1, {"ids": max_ids, "limit": 1, "depth": 1}, True), "nemochonk")
        self.assertEqual(len(wire), MAX_BODY)

    def test_lora_cli_plumbing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exe = root / "exe"
            exe.write_text("#!/bin/sh\n")
            exe.chmod(0o755)
            lora = root / "adapter.gguf"
            lora.write_bytes(b"GGUF")
            with patch("src.serve.nemochonk_target", return_value=("", {})), \
                 patch("src.serve.NemoChonkTokenizer", return_value=SimpleNamespace(max_bytes=0)), \
                 patch("src.models.glimmer.client.Production") as prod:
                SupervisedModel(
                    "nemochonk", exe, exe, exe, None,
                    gpus="0000:01:00.0,0000:02:00.0,0000:03:00.0",
                    production=True, lora=lora, lora_scale=0.75,
                )
            cmd = prod.call_args.args[0]
            self.assertIn("--lora", cmd)
            self.assertEqual(cmd[cmd.index("--lora") + 1], str(lora))
            self.assertIn("--lora-scale", cmd)
            self.assertEqual(cmd[cmd.index("--lora-scale") + 1], "0.75")
            with self.assertRaises(ValueError):
                SupervisedModel(
                    "glimmer", exe, exe, exe, exe,
                    gpus="0000:01:00.0", production=True, lora=lora,
                )

    def test_malformed_tool_call_falls_back_to_content(self):
        model = ChatModel("nemochonk", _FakeNemoTokenizer(), depth=1)
        model.production = True
        req = ChatRequest(
            [1], 32, {}, True,
            schemas={"read_file": {"type": "object", "properties": {"path": {"type": "string"}}}},
        )
        # Missing [ARGS] falls back to content preserving [TOOL_CALLS] marker instead of crashing with 500
        deltas = list(model.pieces(req, [1000, TOOL_CALLS, 1002, EOS]))
        self.assertTrue(deltas[-1].stop)
        self.assertIsNone(deltas[-1].call)
        self.assertEqual("".join(d.content for d in deltas), "plan[TOOL_CALLS]42")
        # Unknown tool name preserves [TOOL_CALLS] and [ARGS] markers in fallback content
        deltas_unk = list(model.pieces(req, [TOOL_CALLS, 1002, ARGS, 1004, EOS]))
        self.assertTrue(deltas_unk[-1].stop)
        self.assertIsNone(deltas_unk[-1].call)
        self.assertEqual("".join(d.content for d in deltas_unk), '[TOOL_CALLS]42[ARGS]{"path":"a.py"}')
        # Valid tool name with malformed JSON arguments emits raw tool_calls delta for client repair
        deltas_raw = list(model.pieces(req, [TOOL_CALLS, 1003, ARGS, 1000, EOS]))
        self.assertTrue(deltas_raw[-1].stop)
        self.assertEqual(deltas_raw[-1].call, ("read_file", "plan"))
        self.assertEqual("".join(d.content for d in deltas_raw), "")

    def test_reasoning_effort_aliases(self):
        seen = []

        class _SpyTok(_FakeNemoTokenizer):
            def render(self, messages, effort="high", *, tools=None, json_schema=None):
                seen.append(effort)
                return super().render(messages, effort, tools=tools, json_schema=json_schema)

        model = ChatModel("nemochonk", _SpyTok(), depth=1)
        model.production = True
        msg = [{"role": "user", "content": "hi"}]
        model.prepare({"messages": msg, "reasoning": {"effort": "low"}})
        model.prepare({"messages": msg, "chat_template_kwargs": {"reasoning_effort": "max"}})
        model.prepare({"messages": msg, "reasoning_effort": "low", "reasoning": {"effort": "max"}})
        model.prepare({"messages": msg})
        self.assertEqual(seen, ["low", "max", "low", "high"])

    def test_continue_final_message_and_logprobs_wire_and_deltas(self):
        from src.models.glimmer.frames import LP_ENTRY
        from src.models.nemochonk.chat import END_INST, INST, NemoChonkTokenizer

        # Test NemoChonkTokenizer.render continue_final without full GGUF
        tok = object.__new__(NemoChonkTokenizer)
        tok.encode = lambda text, special=False: [1000] if text else []
        ids_empty = tok.render(
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": ""}],
            effort="low", continue_final=True,
        )
        self.assertEqual(ids_empty[-3:], [END_INST, THINK, END_THINK])
        self.assertNotIn(EOS, ids_empty)
        ids_prefill = tok.render(
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "{"}],
            effort="low", continue_final=True,
        )
        self.assertEqual(ids_prefill[-4:], [END_INST, THINK, END_THINK, 1000])
        with self.assertRaises(ValueError):
            tok.render([{"role": "user", "content": "hi"}], effort="low", continue_final=True)

        # Test logprobs frame round-trip + NemoChonkProgress + OpenAI delta formatting
        model = ChatModel("nemochonk", _FakeNemoTokenizer(), depth=1)
        model.production = True
        req = model.prepare({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0, "logprobs": True, "top_logprobs": 2, "max_completion_tokens": 4,
        })
        self.assertEqual(req.row["n_logprobs"], 3)
        self.assertEqual(req.row["depth"], 0)
        wire = encode(req, "nemochonk")
        prompt = decode_nemochonk(wire, 16384)
        self.assertEqual(prompt.n_logprobs, 3)

        prog = NemoChonkProgress(prompt)
        lp_bytes = LP_ENTRY.pack(1002, -0.1) + LP_ENTRY.pack(1002, -0.1) + LP_ENTRY.pack(1000, -2.5)
        block = BLOCK.pack(b"P", prompt.prompt_tokens, 500_000) + LENGTH.pack(1002) + lp_bytes
        self.assertEqual(prog.accept(block), (1002,))

        deltas = list(model.pieces(req, [(1002, ((1002, -0.1), (1002, -0.1), (1000, -2.5))), EOS]))
        self.assertEqual(deltas[0].content, "42")
        self.assertEqual(deltas[0].logprob["token"], "42")
        self.assertAlmostEqual(deltas[0].logprob["logprob"], -0.1, places=5)
        self.assertEqual(len(deltas[0].logprob["top_logprobs"]), 2)
        self.assertEqual(deltas[0].logprob["top_logprobs"][1]["token"], "plan")

        with self.assertRaises(ValueError):
            model.prepare({"messages": [{"role": "user", "content": "hi"}], "top_logprobs": 5})
        with self.assertRaises(ValueError):
            model.prepare({"messages": [{"role": "user", "content": "hi"}], "logprobs": True, "top_logprobs": 25})
        _ = INST


if __name__ == "__main__":
    unittest.main()
