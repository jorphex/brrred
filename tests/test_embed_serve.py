import asyncio
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import httpx
from tiny import metadata

from src.embed_serve import EMBED_DIM, MODEL_ID, EmbedWorker, create_embed_app


class EmbedServeTest(unittest.TestCase):
    def test_document_longer_than_4096_bytes_fits_token_budget(self):
        with patch("src.embed_serve.read_shards", return_value=(metadata(), [])), \
             patch("src.embed_serve.resolve_gpus", return_value=([], [], [])):
            worker = EmbedWorker(Mock(), Mock(), "0000:02:00.0")
        worker.proc = Mock()
        worker.proc.poll.return_value = None
        worker.proc.stdout.read.return_value = bytes(EMBED_DIM * 4)
        _, tokens = worker.embed_batch([" hello" * 1024])
        self.assertEqual(tokens, 1025)

    def test_health_ready_models_and_embeddings(self):
        worker = Mock()
        worker.model = Path("/models/embedding/Qwen3-Embedding-8B-Q8_0.gguf")
        worker.ready.return_value = True
        worker.embed_batch.return_value = ([[0.5, -0.5], [0.1, 0.2]], 8)
        app = create_embed_app(worker)

        async def run():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                self.assertEqual((await client.get("/health")).json(), {"status": "ok"})
                self.assertEqual((await client.get("/ready")).status_code, 200)
                models = (await client.get("/v1/models")).json()["data"]
                self.assertEqual([m["id"] for m in models], [MODEL_ID, worker.model.name])
                for model in (MODEL_ID, worker.model.name):
                    reply = await client.post("/v1/embeddings", json={"input": ["hello", "world"], "model": model})
                    self.assertEqual(reply.json()["model"], model)
                r = await client.post("/v1/embeddings", json={"input": ["hello", "world"], "model": "any"})
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertEqual(len(body["data"]), 2)
                self.assertEqual(body["data"][0]["embedding"], [0.5, -0.5])
                self.assertEqual(body["usage"], {"prompt_tokens": 8, "total_tokens": 8})
                bad = await client.post("/v1/embeddings", json={"input": []})
                self.assertEqual(bad.status_code, 400)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
