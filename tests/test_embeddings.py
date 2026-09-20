import json
from datetime import datetime, timezone
from urllib.request import Request

import pytest

from strict_memory_mcp.embeddings import HashEmbedder, OpenAICompatibleEmbedder
from strict_memory_mcp.store import Store, fmt

NOW = datetime(2026, 9, 19, 12, 0, tzinfo=timezone.utc)


def topics(store):
    store.create_topic("", "alpha-domain", "Container orchestration and cluster rollout details.", "Alpha is a distinct topic for these facts.", NOW)
    store.create_topic("", "beta-preference", "Personal writing preferences and communication style.", "Beta is a distinct topic for these facts.", NOW)


def write(store, summary, body="Details are recorded here.", now=NOW):
    return store.write_memory("", summary, body, ["alpha-domain", "beta-preference"], now=now)


def test_hash_embedder_is_deterministic_and_normalized():
    embedder = HashEmbedder()
    first, second = embedder.embed(["red apple", "red fruit"])
    assert first == embedder.embed(["red apple"])[0]
    assert sum(value * value for value in first) == pytest.approx(1)
    assert sum(a * b for a, b in zip(first, second, strict=True)) > 0


def test_hybrid_retrieves_paraphrase_and_as_of_filters(tmp_path):
    store = Store(tmp_path / "m.db", embedder=HashEmbedder())
    topics(store)
    write(store, "The deployment uses a red apple process.")
    write(store, "The deployment uses a blue pear process.", now=NOW)
    result = store.search_memories("", "crimson apple", now=NOW)
    assert result["ranking"] == "hybrid"
    assert result["results"][0]["id"] == 1
    assert "score" in result["results"][0]
    old = store.write_memory("", "The old green grape process was retired.", "Details.", ["alpha-domain", "beta-preference"], now=NOW)
    later = store.search_memories("", "green grape", as_of=fmt(NOW), now=NOW)
    assert old["id"] in [item["id"] for item in later["results"]]
    store.close()


def test_failure_writes_and_backfill(tmp_path):
    class Failing:
        dim = 3
        model = "failing"

        def embed(self, texts):
            raise RuntimeError("offline")

    store = Store(tmp_path / "m.db", embedder=Failing())
    topics(store)
    write(store, "A memory survives an embedding outage.")
    assert store.read_memory("", 1)["id"] == 1
    assert store.backfill_embeddings() == {"embedded": 0, "skipped": 0, "failed": 1}
    store.close()


def test_text_hash_skip_and_model_change(tmp_path):
    first = HashEmbedder()
    store = Store(tmp_path / "m.db", embedder=first)
    topics(store)
    write(store, "A stable memory has a stable embedding.")
    timestamp = store.conn.execute("SELECT updated_at FROM memory_embeddings WHERE memory_id = 1").fetchone()[0]
    assert store.backfill_embeddings() == {"embedded": 0, "skipped": 1, "failed": 0}
    assert store.conn.execute("SELECT updated_at FROM memory_embeddings WHERE memory_id = 1").fetchone()[0] == timestamp
    store.embedder = HashEmbedder(32)
    assert store.backfill_embeddings() == {"embedded": 1, "skipped": 0, "failed": 0}
    assert store.conn.execute("SELECT dim FROM memory_embeddings WHERE memory_id = 1").fetchone()[0] == 32
    store.close()


def test_openai_request_shape(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"data": [{"index": 0, "embedding": [1.0, 2.0]}]}).encode()

    def urlopen(request: Request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        captured["auth"] = request.get_header("Authorization")
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    embedder = OpenAICompatibleEmbedder("https://example.test/v1/", "secret", "model", timeout=7)
    assert embedder.embed(["hello"]) == [[1.0, 2.0]]
    assert captured == {
        "url": "https://example.test/v1/embeddings",
        "body": {"input": ["hello"], "model": "model"},
        "auth": "Bearer secret",
        "timeout": 7,
    }
