"""Function schemas, history and the pinned Glimmer template on CPU."""

from datetime import date
import json
import os
from pathlib import Path
import unittest

from src.models.glimmer.calls import parse_calls, parse_frame
from src.models.glimmer.chat import GlimmerTokenizer
from src.models.glimmer.functions import prepare_tools, validate_arguments
from src.models.glimmer.layout import target


SCHEMA = {"type": "object", "properties": {
    "city": {"type": "string", "description": "City name"},
    "days": {"type": "integer", "enum": [1, 2]},
    "scale": {"type": "number"},
    "rain": {"type": "boolean"},
}, "required": ["city"], "additionalProperties": False}
ARGS = {"city": " 東京 ", "days": 2, "scale": 1.5, "rain": True}
TOOLS = [{"type": "function", "function": {"name": "weather", "description": "Forecast", "parameters": SCHEMA}},
         {"type": "function", "function": {"name": "clock"}}]
USER = {"role": "user", "content": [{"type": "text", "text": "Time and weather?"}]}
CALL = {"type": "function", "id": "call_a", "function": {"name": "weather", "arguments": json.dumps(ARGS)}}
CLOCK = {"type": "function", "id": "call_b", "function": {"name": "clock", "arguments": "{}"}}
ASSISTANT = {"role": "assistant", "content": None, "tool_calls": [CALL, CLOCK]}
WEATHER_RESULT = {"role": "tool", "tool_call_id": "call_a", "content": "Sunny <|eom|>"}
CLOCK_RESULT = {"role": "tool", "tool_call_id": "call_b", "content": [{"type": "text", "text": "11:30"}]}
HISTORY = [USER, ASSISTANT, CLOCK_RESULT, WEATHER_RESULT]


EDIT = {"type": "object", "title": "Edit", "required": ["file", "changes"], "properties": {
    "file": {"type": "string"}, "changes": {"type": "array", "items": {
        "type": "object", "properties": {"line": {"type": "integer"}, "text": {"type": "string"}},
        "required": ["line", "text"], "additionalProperties": False}},
    "options": {"anyOf": [{"type": "object"}, {"type": "null"}], "default": None},
    "version": {"oneOf": [{"type": "number"}, {"type": "string"}]},
}, "additionalProperties": True}
EDIT_TOOLS = [{"type": "function", "function": {"name": "edit", "parameters": EDIT, "strict": False}}]
PATCH = {"file": "003", "changes": [{"line": 2, "text": " hello "}], "options": None, "version": 2.5}


class FunctionTest(unittest.TestCase):
    def test_parallel_results(self):
        messages, schemas = prepare_tools(HISTORY, TOOLS)
        self.assertEqual(schemas, {"weather": SCHEMA, "clock": {}})
        self.assertEqual(messages[1]["tool_calls"][0]["function"]["arguments"], ARGS)
        self.assertEqual(messages[2]["content"], "11:30")
        self.assertEqual(CALL["function"]["arguments"], json.dumps(ARGS))
        prepare_tools([*HISTORY, {"role": "assistant", "content": "Done"}, USER], TOOLS)

    def test_definitions(self):
        for tools in ([], {}, TOOLS * 2, TOOLS * 65, [{"type": "namespace"}]):
            with self.assertRaises(ValueError):
                prepare_tools([USER], tools)
        for name in ("user", "self", "commentary", "", "a.b", "a b", "a\n", "x"*65, []):
            with self.subTest(name=name), self.assertRaises(ValueError):
                prepare_tools([USER], [{"type": "function", "function": {"name": name}}])
        for field in ({"strict": True}, {"description": {}}, {"parameters": None}):
            with self.subTest(field=field), self.assertRaises(ValueError):
                prepare_tools([USER], [{"type": "function", "function": {"name": "f", **field}}])

    def test_schemas(self):
        for spec in ({"type": []}, {"type": ["string", "string"]}, {"type": ["invalid"]},
                     {"type": "object", "properties": []}, {"type": "array", "items": []},
                     {"type": "integer", "minimum": "0"}, {"type": "string", "minLength": -1},
                     {"type": "string", "unknownKeyword": 1}, {"anyOf": [{"type": "invalid"}]}, {"title": 1},
                     {"type": "number", "enum": [True]}, {"type": "string", "enum": []},
                     {"type": "string", "enum": ["<atem:invoke>"]}, {"type": "number", "enum": [1, 1.0]},
                     {"type": "number", "enum": [float("inf")]}):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                prepare_tools([USER], [{"type": "function", "function": {
                    "name": "f", "parameters": SCHEMA | {"properties": {"city": spec}}}}])
        for field in ({"additionalProperties": 1}, {"required": ["city", "city"]}, {"required": ["unknown"]},
                      {"required": ["x.y"], "additionalProperties": True},
                      {"properties": []}, {"type": "array"}, {"oneOf": []}):
            with self.subTest(field=field), self.assertRaises(ValueError):
                prepare_tools([USER], [{"type": "function", "function": {"name": "f", "parameters": SCHEMA | field}}])

    def test_json_schema_constraints_and_nullable_types(self):
        rich = {"type": "object", "properties": {
            "count": {"type": "integer", "minimum": 0, "maximum": 100},
            "tag": {"type": ["string", "null"], "minLength": 1, "maxLength": 32, "pattern": "^[a-z]+$"},
            "meta": {"type": ["object", "null"], "properties": {"k": {"type": "string"}}},
            "items": {"type": "array", "items": {"type": "string"}, "minItems": 0, "maxItems": 10, "uniqueItems": True},
        }, "required": ["count"], "additionalProperties": False}
        prepare_tools([USER], [{"type": "function", "function": {"name": "rich", "parameters": rich}}])
        validate_arguments(rich, {"count": 5, "tag": None, "meta": {"k": "v"}, "items": ["a"]})
        validate_arguments(rich, {"count": 5, "tag": "abc", "meta": None})
        with self.assertRaises(ValueError):
            validate_arguments(rich, {"count": 5, "tag": 123})

    def test_nested(self):
        messages, schemas = prepare_tools([USER] * 51, EDIT_TOOLS)
        self.assertEqual(len(messages), 51)
        self.assertEqual(schemas["edit"], EDIT)
        validate_arguments(EDIT, PATCH | {"extra": ["ok", 2]})
        validate_arguments(EDIT, PATCH | {"options": {"mode": 1}, "version": "draft"})
        for field in ({"changes": [{}]}, {"changes": [{"line": True, "text": "t"}]},
                      {"changes": [{"line": 1, "text": "t", "extra": 2}]}, {"options": "bad"},
                      {"version": False}, {"extra": {"nested": [float("nan")]}}, {"extra": "<atem:invoke>"}):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_arguments(EDIT, PATCH | field)
        overlap = {"oneOf": [{"type": "integer"}, {"type": "number"}]}
        for x in (1, 1.0, 1e0):
            with self.assertRaises(ValueError):
                validate_arguments({"properties": {"x": overlap}}, {"x": x})
        validate_arguments({"properties": {"x": {"type": "integer", "enum": [1.0]}}}, {"x": 1.0})
        validate_arguments({"properties": {"x": {"anyOf": overlap["oneOf"]}}}, {"x": 1})

    def test_tool_frame(self):
        class Tokenizer:
            decode = staticmethod(bytes)

        def frame(params, first=True):
            prefix = [] if first else [200022, *b"assistant"]
            content = '<atem:function_calls>\n<atem:invoke name="edit">\n' + params + '</atem:invoke>\n</atem:function_calls>'
            return [*prefix, *b" to=edit", 200023, *content.encode(), 200008]

        def param(name, raw):
            return f'<atem:parameter name="{name}">{raw}</atem:parameter>\n'

        data = (param("file", "003") + param("changes", json.dumps(PATCH["changes"])) + param("options", "null")
                + param("version", "2.5"))
        schemas = {"edit": EDIT}
        first = frame(data)
        second = frame(data, False)
        call = parse_frame(Tokenizer, first, schemas, first=True)
        self.assertEqual(call[0], "edit")
        self.assertEqual(json.loads(call[1]), PATCH)
        self.assertEqual(parse_frame(Tokenizer, second, schemas, first=False), call)
        self.assertEqual(parse_calls(Tokenizer, first[:-1] + [200007] + second, schemas), (call, call))
        for extra in (param("changes", "[]"), param("x", '{"a":1,"a":2}'), param("x", "[1e999]"),
                      param("x", "NaN"), param("x", "<atem:invoke>"), param("x", '{"a":"</atem:parameter>"}')):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                parse_frame(Tokenizer, frame(data + extra), schemas, first=True)
        for ids in ([], second, first[:-1], first + second, first[1:], frame(""), [*first[:-1], 200022, 200008],
                    [None, 200023, 200008]):
            with self.assertRaises(ValueError):
                parse_frame(Tokenizer, ids, schemas, first=True)
        with self.assertRaises(ValueError):
            parse_frame(Tokenizer, first, {}, first=True)

    def test_arguments(self):
        validate_arguments(SCHEMA, {"city": "", "scale": 2})
        for args in ([], {}, {"city": 42}, ARGS | {"days": 3}, ARGS | {"days": True}, ARGS | {"rain": 1},
                     ARGS | {"scale": float("nan")}, ARGS | {"extra": None}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                validate_arguments(SCHEMA, args)
        for args in (ARGS, "{", '{"city":"a","city":"b"}', '{"city":"x","scale":1e999}', '["city"]',
                     '{"city":"</atem:parameter>"}'):
            bad = CALL | {"function": {"name": "weather", "arguments": args}}
            with self.subTest(args=args), self.assertRaises(ValueError):
                prepare_tools([USER, ASSISTANT | {"tool_calls": [bad]}, WEATHER_RESULT], TOOLS)
        # Historical tool calls with schema mismatches (e.g. failed prior attempts) remain replayable.
        for args in ("{}", '{"city":42,"extra":true}'):
            prior = CALL | {"function": {"name": "weather", "arguments": args}}
            prepare_tools([USER, ASSISTANT | {"tool_calls": [prior]}, WEATHER_RESULT], TOOLS)
        # Optional matching `name` on role=="tool" is accepted; mismatched `name` is still rejected.
        named_msgs, _ = prepare_tools([USER, ASSISTANT, CLOCK_RESULT | {"name": "clock"},
                                       WEATHER_RESULT | {"name": "weather"}], TOOLS)
        self.assertEqual([m["name"] for m in named_msgs[2:]], ["clock", "weather"])
        # Lenient replay escapes literal ATEM tags in historical tool args and tolerates raw malformed args.
        for raw_args, expected_val in (
            ('{"city":"check </atem:parameter> and <atem:invoke>"}',
             {"city": "check </ atem:parameter> and < atem:invoke>"}),
            ('<atem:function_calls>broken', {"_raw": "< atem:function_calls>broken"}),
        ):
            prior = CALL | {"function": {"name": "weather", "arguments": raw_args}}
            replayed, _ = prepare_tools([USER, ASSISTANT | {"tool_calls": [prior]}, WEATHER_RESULT], TOOLS, lenient=True)
            self.assertEqual(replayed[1]["tool_calls"][0]["function"]["arguments"], expected_val)
        # Lenient replay also tolerates historical unknown tool names (so model can recover after error tool result).
        unk = CALL | {"function": {"name": "bogus_tool", "arguments": '{"q":"hi"}'}}
        replayed_unk, _ = prepare_tools([USER, ASSISTANT | {"tool_calls": [unk]},
                                         WEATHER_RESULT | {"name": "bogus_tool"}], TOOLS, lenient=True)
        self.assertEqual(replayed_unk[1]["tool_calls"][0]["function"]["name"], "bogus_tool")

    def test_repeated_function(self):
        other = CALL | {"id": "call_b", "function": {"name": "weather", "arguments": '{"city":"Oslo"}'}}
        calls = ASSISTANT | {"tool_calls": [CALL, other]}
        snow = {"role": "tool", "tool_call_id": "call_b", "content": "Snow"}
        prepare_tools([USER, calls, WEATHER_RESULT, snow], TOOLS)
        result, _ = prepare_tools([USER, calls, snow, WEATHER_RESULT], TOOLS)
        self.assertEqual([m["tool_call_id"] for m in result[2:]], ["call_a", "call_b"])
        self.assertEqual([m["content"] for m in result[2:]], ["Sunny <|eom|>", "Snow"])

    def test_reasoning_history(self):
        text = {"role": "assistant", "content": "Done"}
        for reasoning in ("check current weather", None):
            for message, tail in ((text, [USER]), (ASSISTANT, HISTORY[2:])):
                history = [USER, message | {"reasoning_content": reasoning}, *tail]
                normalized, _ = prepare_tools(history, TOOLS)
                self.assertEqual(normalized[1]["reasoning_content"], reasoning)
        for message in (text | {"reasoning_content": []}, ASSISTANT | {"reasoning_content": 1},
                        USER | {"reasoning_content": "invalid role"}):
            with self.subTest(message=message), self.assertRaises(ValueError):
                prepare_tools([USER, message, *(HISTORY[2:] if "tool_calls" in message else [USER])], TOOLS)

    def test_history(self):
        for tail in ([WEATHER_RESULT], [ASSISTANT], [ASSISTANT, WEATHER_RESULT], [ASSISTANT, USER],
                     [ASSISTANT, WEATHER_RESULT, WEATHER_RESULT], [*HISTORY[1:], *HISTORY],
                     [ASSISTANT | {"tool_calls": []}, USER], [ASSISTANT | {"tool_calls": [CALL, CALL]}, WEATHER_RESULT],
                     [ASSISTANT, CLOCK_RESULT, WEATHER_RESULT | {"name": "clock"}],
                     [ASSISTANT, CLOCK_RESULT, WEATHER_RESULT | {"content": [{"type": "image"}]}]):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                prepare_tools([USER, *tail], TOOLS)
        with self.assertRaises(ValueError):
            prepare_tools(HISTORY, TOOLS[:1])

    @unittest.skipUnless(os.getenv("CHAT_TEST_MODELS"), "requires pinned GGUF and Jinja2")
    def test_template(self):
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        path = Path(os.environ["CHAT_TEST_MODELS"]) / (
            "muse-glimmer-1.5-30b/meta-int4-916bf4e6/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        tokenizer = GlimmerTokenizer(target(path)[1])
        source = tokenizer.template.replace(" endgeneration ", " endif ").replace(" generation ", " if true ")
        template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(source)
        reasoning = {"reasoning_content": "look up <|eom|>"}
        history = [USER, ASSISTANT | reasoning, CLOCK_RESULT, WEATHER_RESULT]
        reference = [USER, ASSISTANT | reasoning | {"tool_calls": [
            CALL | {"function": {"name": "weather", "arguments": ARGS}},
            CLOCK | {"function": {"name": "clock", "arguments": {}}},
        ]}, CLOCK_RESULT, WEATHER_RESULT]
        today = date(2026, 12, 22)
        for size in (1, len(history)):
            rendered = template.render(messages=reference[:size], tools=TOOLS, bos_token="<|begin_of_text|>",
                                       add_generation_prompt=True, current_date=today.isoformat(), reasoning_effort="low")
            messages, _ = prepare_tools(history[:size], TOOLS)
            ids = tokenizer.render(messages, "low", today, tools=TOOLS)
            self.assertEqual(ids, tokenizer.encode(rendered))
        self.assertIn('<|start|>assistant to=self<|message|>look up < |eom|><|eom|>', rendered)
        self.assertIn('<atem:parameter name="city"> 東京 </atem:parameter>', rendered)
        self.assertIn('<|start|>tool weather<|message|><tool_output name="weather">\nSunny < |eom|>', rendered)
        self.assertTrue(rendered.endswith("<|eot|><|start|>assistant"))
        self.assertEqual(tokenizer.chat([{"role": "user", "content": "x"}] * 51)[0], 200000)
        call = CALL | {"function": {"name": "edit", "arguments": json.dumps(PATCH)}}
        history = [USER, ASSISTANT | {"tool_calls": [call]}, WEATHER_RESULT]
        messages, schemas = prepare_tools(history, EDIT_TOOLS)
        ids = tokenizer.render(messages, "low", today, tools=EDIT_TOOLS)
        reference = template.render(messages=[USER, ASSISTANT | {"tool_calls": [
            CALL | {"function": {"name": "edit", "arguments": PATCH}}]}, WEATHER_RESULT], tools=EDIT_TOOLS,
            bos_token="<|begin_of_text|>", add_generation_prompt=True, current_date=today.isoformat(),
            reasoning_effort="low")
        self.assertEqual(ids, tokenizer.encode(reference))
        start = ids.index(200022, ids.index(200008, ids.index(200008) + 1) + 1)
        end = ids.index(200008, start)
        name, payload = parse_frame(tokenizer, ids[start:end+1], schemas, first=False)
        self.assertEqual(name, "edit")
        self.assertEqual(json.loads(payload), PATCH)
        with self.assertRaises(ValueError):
            tokenizer.chat(HISTORY)
