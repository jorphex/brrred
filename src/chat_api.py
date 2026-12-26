"""Authenticated Chat Completions for a single, externally supervised text model."""

import asyncio
from collections import deque
from concurrent.futures import CancelledError
import hmac
import json
import sys
import threading
import time
import traceback
from typing import NamedTuple
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from src.chat_model import ToolCalls
from src.models.glimmer.channels import Delta


class _Result(NamedTuple):
    reason: str
    usage: dict
    tool_calls: list[dict]
    timings: dict | None = None
    logprobs: list[dict] | None = None


def _error(status, message, code=None):
    kind = {401: "authentication_error", 429: "rate_limit_error", 500: "server_error"}
    detail = {"message": message, "type": kind.get(status, "invalid_request_error"),
              "param": None, "code": code}
    headers = {401: {"WWW-Authenticate": "Bearer"}, 429: {"Retry-After": "1"}}.get(status)
    return HTTPException(status, {"error": detail}, headers)


async def _body(request: Request, max_bytes):
    raw = bytearray()
    async for part in request.stream():
        if len(raw) + len(part) > max_bytes:
            raise _error(413, f"Request exceeds {max_bytes >> 20} MiB.")
        raw.extend(part)
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        raise _error(400, "Expected a JSON object.")
    if not isinstance(body, dict):
        raise _error(400, "Expected a JSON object.")
    return body


def _call(name, arguments):
    return {"id": "call_" + uuid.uuid4().hex, "type": "function",
            "function": {"name": name, "arguments": arguments}}


def _split_stop(text, stops):
    # Hold only a suffix which can still become a stop across token boundaries.
    match = min((pos for s in stops if (pos := text.find(s)) >= 0), default=None)
    if match is not None:
        return text[:match], "", True
    keep = 0
    for s in stops:
        for n in range(min(len(text), len(s)-1), keep, -1):
            if text.endswith(s[:n]):
                keep = n
                break
    end = len(text) - keep
    return text[:end], text[end:], False


def _generate(model, request, job):
    count = reasoning = 0
    reason = None
    calls = []
    lp_items = [] if getattr(request, "row", {}).get("n_logprobs") else None
    visible = invalid = False
    pending = ""
    production = getattr(model, "production", False)
    tokens = model.generate(request, cancel=job.cancel) if production else model.generate(request)
    for token in tokens:
        count += 1
        # Drain through postchecks even if the backend violates the token contract.
        if invalid or reason or count > request.limit:
            invalid = True
        elif isinstance(token, Delta):
            reasoning += token.reasoning
            if token.content:
                text, pending, matched = _split_stop(pending + token.content, request.stop)
                if text:
                    ev = {"content": text}
                    if token.logprob is not None:
                        ev["_logprob"] = token.logprob
                        if lp_items is not None:
                            lp_items.append(token.logprob)
                    job.token(ev)
                if matched:
                    # Closing the token generator cancels and drains the private
                    # worker channel before the next queued request can start.
                    tokens.close()
                    reason = "tool_calls" if calls else "stop"
                    break
            elif token.logprob is not None and lp_items is not None:
                lp_items.append(token.logprob)
            if token.reasoning_content:
                job.token({"reasoning_content": token.reasoning_content})
            if token.call:
                if pending and (token.stop or not request.parallel):
                    job.token({"content": pending})
                    pending = ""
                call = _call(*token.call)
                job.token({"tool_calls": [dict(call, index=len(calls))]})
                calls.append(call)
                if not request.parallel:
                    tokens.close()
                    reason = "tool_calls"
                    break
            if token.stop:
                reason = "tool_calls" if calls else "stop"
        elif token is None:
            reason = "stop"
        elif isinstance(token, ToolCalls) and token.calls and not visible:
            reason = "tool_calls"
            calls = [_call(*call) for call in token.calls]
        elif isinstance(token, str):
            if token:
                visible = True
                job.token({"content": token})
        else:
            invalid = True
    if invalid or (not reason and count != request.limit):
        raise RuntimeError("Invalid generation result")
    if pending:
        job.token({"content": pending})
    usage = {"prompt_tokens": request.prompt_tokens, "completion_tokens": count,
             "total_tokens": request.prompt_tokens + count}
    timings = None
    if production:
        status = (model.request_status() if hasattr(model, "request_status")
                  else model.status() if hasattr(model, "status") else {})
        cached = status.get("cached_tokens", 0)
        usage.update(prompt_tokens_details={"cached_tokens": cached},
                     completion_tokens_details={"reasoning_tokens": reasoning})
        if "pp" in status or "tg" in status:
            pp = float(status.get("pp", 0.0))
            tg = float(status.get("tg", 0.0))
            prompt_n = max(0, request.prompt_tokens - cached)
            pred_n = max(0, count - 1)
            timings = {
                "cache_n": cached,
                "prompt_n": prompt_n,
                "prompt_ms": round(prompt_n * 1000 / pp, 2) if pp > 0 else 0.0,
                "prompt_per_second": round(pp, 2),
                "predicted_n": pred_n,
                "predicted_ms": round(pred_n * 1000 / tg, 2) if tg > 0 else 0.0,
                "predicted_per_second": round(tg, 2),
            }
    return _Result(reason or "length", usage, calls, timings, lp_items)


async def _stream(meta, first, output, include_usage):
    def event(data):
        return f"data: {json.dumps(data)}\n\n"

    def chunk(delta, reason=None, extra=None, logprobs=None):
        choice = {"index": 0, "delta": delta, "finish_reason": reason}
        if logprobs is not None:
            choice["logprobs"] = logprobs
        payload = {**meta, "choices": [choice]}
        if extra:
            payload.update(extra)
        return event(payload)

    meta["object"] = "chat.completion.chunk"
    if include_usage:
        meta["usage"] = None
    content = None if isinstance(first, _Result) and first.tool_calls else ""
    yield chunk({"role": "assistant", "content": content})
    item = first
    streamed = False
    while isinstance(item, dict):
        lp = item.pop("_logprob", None)
        streamed |= "tool_calls" in item
        yield chunk(item, logprobs={"content": [lp]} if lp is not None else None)
        item = await output.get()
    if isinstance(item, HTTPException):
        yield event(item.detail)
        return
    if item.tool_calls and not streamed:
        yield chunk({"tool_calls": [{"index": i, **call} for i, call in enumerate(item.tool_calls)]})
    extra = {"timings": item.timings} if item.timings else None
    yield chunk({}, item.reason, extra=None if include_usage else extra)
    if include_usage:
        payload = {**meta, "choices": [], "usage": item.usage}
        if extra:
            payload.update(extra)
        yield event(payload)
    yield "data: [DONE]\n\n"


def create_app(model, *, api_key: str | None, lifespan=None, queue_size: int = 0, any_model: bool = False,
               max_concurrent: int = 1):
    """Serve one model per process. The adapter supplies public text deltas or completed tool calls."""
    if api_key is not None and (not api_key or not api_key.isascii() or any(c.isspace() for c in api_key)):
        raise ValueError("Expected a nonempty ASCII bearer token without whitespace")
    if type(queue_size) is not int or queue_size < 0:
        raise ValueError("Expected a nonnegative integer queue size")
    if type(max_concurrent) is not int or max_concurrent < 1:
        raise ValueError("Expected a positive integer max_concurrent")

    async def authorize(request: Request):
        headers = request.headers.getlist("authorization")
        scheme, _, key = headers[0].partition(" ") if len(headers) == 1 else ("", "", "")
        if scheme.lower() != "bearer" or not hmac.compare_digest(key.encode(), api_key.encode()):
            raise _error(401, "Invalid API key.", "invalid_api_key")

    app = FastAPI(openapi_url=None, lifespan=lifespan)
    auth = [] if api_key is None else [Depends(authorize)]
    info = {"id": model.id, "object": "model", "created": int(time.time()), "owned_by": "local"}
    lock = threading.Lock()
    active_jobs = set()
    waiting = deque()  # Queued jobs waiting for a free execution slot.

    @app.exception_handler(HTTPException)
    async def error_response(request, exc):
        return JSONResponse(exc.detail, status_code=exc.status_code, headers=exc.headers)

    def status():
        return model.status() if hasattr(model, "status") else {"ready": True}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        available = status()["ready"]
        return JSONResponse({"ready": available}, status_code=200 if available else 503)

    @app.get("/metrics")
    async def metrics():
        public = {"ready", "gpu_temp_c", "free_vram_mib", "pp", "tg", "cached_tokens"}
        result = {key: value for key, value in status().items() if key in public}
        with lock:
            extra = {"active_slots": len(active_jobs), "max_concurrent": max_concurrent} if max_concurrent > 1 else {}
            return {**result, "active": bool(active_jobs), "queued": len(waiting), "queue_size": queue_size, **extra}

    @app.get("/v1/models", dependencies=auth)
    async def models():
        return {"object": "list", "data": [info]}

    @app.get("/v1/models/{model_id:path}", dependencies=auth)
    async def retrieve(model_id: str):
        if not any_model and model_id != model.id:
            raise _error(404, "Unknown model.", "model_not_found")
        return info | {"id": model_id} if any_model else info

    @app.post("/tokenize", dependencies=auth)
    async def tokenize(request: Request):
        if not hasattr(model, "tokenize"):
            raise _error(501, "Tokenization is not supported by this model.", "not_implemented")
        try:
            body = json.loads(await request.body())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _error(400, "Invalid JSON body.") from exc
        if not isinstance(body, dict):
            raise _error(400, "Expected a JSON object.")
        try:
            tokens = model.tokenize(body)
        except ValueError as exc:
            raise _error(400, str(exc)) from exc
        return {"tokens": tokens, "count": len(tokens)}

    @app.post("/detokenize", dependencies=auth)
    async def detokenize(request: Request):
        if not hasattr(model, "detokenize"):
            raise _error(501, "Detokenization is not supported by this model.", "not_implemented")
        try:
            body = json.loads(await request.body())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _error(400, "Invalid JSON body.") from exc
        if not isinstance(body, dict):
            raise _error(400, "Expected a JSON object.")
        try:
            content = model.detokenize(body)
        except ValueError as exc:
            raise _error(400, str(exc)) from exc
        return {"content": content}

    @app.get("/props", dependencies=auth)
    async def props():
        if hasattr(model, "props"):
            return model.props()
        return {"model_alias": model.id, "default_generation_settings": {}, "total_slots": max_concurrent}

    class Job:
        def __init__(self, body):
            self.body = body
            self.loop = asyncio.get_running_loop()
            self.output = asyncio.Queue()
            self.cancel = threading.Event()

        def publish(self, item):
            if not self.cancel.is_set():
                self.loop.call_soon_threadsafe(self.output.put_nowait, item)

        def token(self, text):
            with lock:
                self.publish(text)

        def withdraw(self):
            with lock:
                if self in active_jobs:
                    self.cancel.set()
                elif self in waiting:
                    waiting.remove(self)

    def run(job):
        try:
            try:
                request = model.prepare(job.body)
            except ValueError as exc:
                return _error(400, str(exc))
            return _generate(model, request, job)
        except CancelledError:
            return _error(499, "Client disconnected.")
        except Exception:
            traceback.print_exc(file=sys.stderr)
            return _error(500, "Model execution failed.")

    def drain(job):
        while True:
            result = run(job)
            with lock:
                active_jobs.discard(job)
                job.publish(result)
                if not waiting:
                    return
                job = waiting.popleft()
                active_jobs.add(job)

    def submit(job):
        with lock:
            if len(active_jobs) + len(waiting) >= max_concurrent + queue_size:
                raise _error(429, "Model is busy.")
            if len(active_jobs) < max_concurrent:
                active_jobs.add(job)
                try:
                    threading.Thread(target=drain, args=(job,), daemon=False).start()
                except RuntimeError:
                    active_jobs.discard(job)
                    raise _error(500, "Model execution failed.")
            else:
                waiting.append(job)

    class Completion(Response):
        def __init__(self, body, meta, stream, include_usage):
            super().__init__()
            self.job = Job(body)
            self.meta = meta
            self.stream = stream
            self.include_usage = include_usage

        async def __call__(self, scope, receive, send):
            job = self.job
            submit(job)

            async def listen():
                # The body is consumed. Withdraw before yielding, so the producer
                # cannot promote an abandoned job while the HTTP task wakes up.
                await receive()
                job.withdraw()
                job.output.put_nowait(_error(499, "Client disconnected."))

            disconnect = asyncio.create_task(listen())
            try:
                item = await job.output.get()
                if isinstance(item, HTTPException):
                    raise item
                if self.stream:
                    chunks = _stream(self.meta, item, job.output, self.include_usage)
                    response = StreamingResponse(chunks, media_type="text/event-stream",
                                                 headers={"Cache-Control": "no-cache"})
                    # Keep a single ASGI receiver across prefill and streaming.
                    await response.stream_response(send)
                else:
                    response = await reply(self.meta, item, job.output)
                    await response(scope, receive, send)
            finally:
                job.withdraw()
                disconnect.cancel()
                await asyncio.gather(disconnect, return_exceptions=True)

    @app.post("/v1/chat/completions", dependencies=auth)
    async def complete(request: Request):
        body = await _body(request, getattr(model, "max_request_bytes", 1 << 20))
        name = body.pop("model", None)
        if any_model:
            if name is not None and not isinstance(name, str):
                raise _error(400, "Expected a model ID string.")
            name = name or model.id
        else:
            if not isinstance(name, str) or not name:
                raise _error(400, "Expected a model ID.")
            if name != model.id:
                raise _error(404, "Unknown model.", "model_not_found")
        n = body.pop("n", 1)
        if type(n) is not int or n != 1:
            raise _error(400, "Only n=1 is supported.")
        stream = body.pop("stream", False)
        if not isinstance(stream, bool):
            raise _error(400, "Expected a boolean stream flag.")
        if not stream and "stream_options" in body and (not any_model or body["stream_options"] is not None):
            raise _error(400, "stream_options requires stream=true.")
        options = body.pop("stream_options", {})
        if any_model and options is None:
            options = {}
        if not isinstance(options, dict) or (not any_model and options.keys() - {"include_usage"}):
            raise _error(400, "Expected stream_options with optional include_usage.")
        include_usage = options.get("include_usage", False)
        if not isinstance(include_usage, bool):
            raise _error(400, "Expected a boolean include_usage flag.")

        meta = {"id": "chatcmpl-" + uuid.uuid4().hex, "model": name, "created": int(time.time())}
        return Completion(body, meta, stream, include_usage)

    async def reply(meta, item, output):
        parts, reasoning = [], []
        while isinstance(item, dict):
            if "content" in item:
                parts.append(item["content"])
            if "reasoning_content" in item:
                reasoning.append(item["reasoning_content"])
            item = await output.get()
        if isinstance(item, HTTPException):
            raise item
        message = {"role": "assistant", "content": None if item.tool_calls and not parts else "".join(parts)}
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        if item.tool_calls:
            message["tool_calls"] = item.tool_calls
        choice = {"index": 0, "message": message, "finish_reason": item.reason}
        if item.logprobs is not None:
            choice["logprobs"] = {"content": item.logprobs}
        payload = {**meta, "object": "chat.completion", "choices": [choice], "usage": item.usage}
        if item.timings:
            payload["timings"] = item.timings
        return JSONResponse(payload)

    return app
