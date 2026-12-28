"""OpenAI-compatible /v1/embeddings HTTP server backed by native HIP Qwen3-Embedding-8B."""

import argparse
import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import struct
import subprocess
import threading

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
import numpy as np
import uvicorn

from src.core.gguf import read_shards
from src.core.tokens import Tokenizer
from src.supervisor import discover_amd_gpus, resolve_gpus, rocm_env

DEFAULT_BINARY = Path(__file__).resolve().parents[1] / "build-prod" / "engine-qwen3-embed"
DEFAULT_CPU_BINARY = Path(__file__).resolve().parents[1] / "build-prod" / "engine-qwen3-embed-cpu"
MODEL_ID = "qwen3-embedding-8b"
EMBED_DIM = 4096
MAX_SEQ = 4096


class EmbedWorker:
    def __init__(self, binary: Path, model: Path, gpu_bdf: str | None = None, *, cpu: bool = False):
        meta, _ = read_shards(model, headers_only=True)
        self.tokenizer = Tokenizer(dict(meta, **{"tokenizer.ggml.add_eos_token": False}))
        # A document can fit the GPU token budget while exceeding the fixture's byte limit.
        self.tokenizer.max_bytes = MAX_SEQ * max(map(len, self.tokenizer.pieces))
        self.eos_id = int(meta["tokenizer.ggml.eos_token_id"])
        self.binary = binary
        self.model = model
        if cpu:
            self.env = os.environ.copy()
        else:
            bdfs, visible, _ = resolve_gpus(gpu_bdf, 1)
            self.env = rocm_env(bdfs, visible)
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None

    def start(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return
            self.proc = subprocess.Popen(
                [str(self.binary), str(self.model)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=self.env,
            )
            line = self.proc.stderr.readline().decode("utf-8", errors="replace").strip()
            if line != "READY":
                err = self.proc.stderr.read().decode("utf-8", errors="replace").strip()
                self.proc.kill()
                self.proc.wait()
                self.proc = None
                raise RuntimeError(f"embedding worker failed to start: {line} {err}".strip())

    def ready(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def embed_batch(self, texts: list[str]) -> tuple[list[list[float]], int]:
        lengths, flat_ids = [], []
        for text in texts:
            try:
                ids = self.tokenizer.encode(text)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="input exceeds tokenizer limits") from exc
            if len(ids) >= MAX_SEQ:
                ids = ids[: MAX_SEQ - 1]
            ids.append(self.eos_id)
            lengths.append(len(ids))
            flat_ids.extend(ids)
        n_seqs = len(lengths)
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                raise RuntimeError("embedding worker is not running")
            payload = (
                struct.pack("<I", n_seqs)
                + struct.pack(f"<{n_seqs}I", *lengths)
                + struct.pack(f"<{len(flat_ids)}i", *flat_ids)
            )
            self.proc.stdin.write(payload)
            self.proc.stdin.flush()
            want = n_seqs * EMBED_DIM * 4
            raw = self.proc.stdout.read(want)
            if len(raw) != want:
                raise RuntimeError("short read from embedding worker")
        arr = np.frombuffer(raw, dtype=np.float32).reshape(n_seqs, EMBED_DIM)
        return arr.tolist(), len(flat_ids)

    def close(self):
        with self.lock:
            if self.proc is None:
                return
            try:
                if self.proc.poll() is None:
                    self.proc.stdin.write(struct.pack("<I", 0))
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
                self.proc.wait()
            finally:
                self.proc = None


def create_embed_app(worker: EmbedWorker, *, api_key: str | None = None, lifespan=None) -> FastAPI:
    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        ok = worker.ready()
        return JSONResponse({"ready": ok}, status_code=200 if ok else 503)

    @app.get("/v1/models")
    async def models():
        # OpenWendy keys existing memory vectors by GGUF filename.
        ids = dict.fromkeys((MODEL_ID, worker.model.name))
        return {"object": "list", "data": [
            {"id": model_id, "object": "model", "owned_by": "local"} for model_id in ids
        ]}

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        if api_key is not None:
            auth = request.headers.get("authorization", "")
            if auth != f"Bearer {api_key}":
                raise HTTPException(status_code=401, detail="invalid API key")
        body = await request.json()
        raw_input = body.get("input")
        if isinstance(raw_input, str):
            texts = [raw_input]
        elif isinstance(raw_input, list) and raw_input and all(isinstance(x, str) for x in raw_input):
            texts = raw_input
        else:
            raise HTTPException(status_code=400, detail="input must be a non-empty string or list of strings")

        vecs, total_tokens = await asyncio.to_thread(worker.embed_batch, texts)
        data = [{"object": "embedding", "index": idx, "embedding": vec} for idx, vec in enumerate(vecs)]

        return {
            "object": "list",
            "data": data,
            "model": body.get("model") or MODEL_ID,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
        }

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="path to Qwen3-Embedding-8B-Q8_0.gguf")
    parser.add_argument("--binary", type=Path, default=None, help="path to engine-qwen3-embed[-cpu]")
    parser.add_argument("--cpu", action="store_true", help="run embeddings on CPU (0 MiB GPU VRAM)")
    parser.add_argument("--gpu", metavar="BDF", help="GPU PCI address (auto-discovered if omitted)")
    parser.add_argument("--host", default="127.0.0.1", help="TCP bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8092, help="TCP listen port (default 8092)")
    parser.add_argument("--no-auth", action="store_true", help="disable bearer auth")
    args = parser.parse_args(argv)

    binary = args.binary or (DEFAULT_CPU_BINARY if args.cpu else DEFAULT_BINARY)
    gpu = None if args.cpu else (args.gpu or discover_amd_gpus(1))
    key = None if args.no_auth else (os.environ.pop("ENGINE_API_KEY", "") or None)
    worker = EmbedWorker(binary.absolute(), args.model.absolute(), gpu, cpu=args.cpu)

    @asynccontextmanager
    async def lifespan(_app):
        await asyncio.to_thread(worker.start)
        try:
            yield
        finally:
            await asyncio.to_thread(worker.close)

    app = create_embed_app(worker, api_key=key, lifespan=lifespan)
    uvicorn.run(app, host=args.host, port=args.port, workers=1, proxy_headers=False, ws="none", access_log=False)


if __name__ == "__main__":
    main()
