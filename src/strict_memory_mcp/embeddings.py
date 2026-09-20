from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
from array import array
from typing import Protocol


class Embedder(Protocol):
    dim: int
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAICompatibleEmbedder:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 20):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.dim = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps({"input": texts, "model": self.model}).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read())
        vectors = [item["embedding"] for item in sorted(payload["data"], key=lambda item: item["index"])]
        if vectors:
            self.dim = len(vectors[0])
        return vectors


class HashEmbedder:
    def __init__(self, dim: int = 64):
        self.dim = dim
        self.model = f"hash-{dim}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dim
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                digest = hashlib.sha256(word.encode()).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                vector[index] += 1.0
            norm = math.sqrt(sum(value * value for value in vector))
            vectors.append([value / norm for value in vector] if norm else vector)
        return vectors


def embedder_from_env(cfg) -> Embedder | None:
    if getattr(cfg, "no_embed", False):
        return None
    api_key = os.environ.get("STRICT_MEMORY_EMBED_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    return OpenAICompatibleEmbedder(
        getattr(cfg, "embed_url", None) or os.environ.get("STRICT_MEMORY_EMBED_URL", "https://api.openai.com/v1"),
        api_key,
        getattr(cfg, "embed_model", None) or os.environ.get("STRICT_MEMORY_EMBED_MODEL", "text-embedding-3-small"),
    )


def vector_blob(vector: list[float]) -> bytes:
    return array("f", vector).tobytes()


def blob_vector(blob: bytes) -> list[float]:
    return array("f", blob)
