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


LOCAL_DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"  # 384-dim, ~130 MB once, a few ms per summary on CPU
OPENAI_DEFAULT_MODEL = "text-embedding-3-small"
BACKENDS = ("auto", "local", "openai", "none")


class LocalEmbedder:
    """CPU embeddings via fastembed (ONNX runtime, no torch). Install with the ``local`` extra.

    The model loads lazily on the first call so that starting the server stays
    instant; the first embed after a fresh install also downloads the model.
    """

    def __init__(self, model: str = LOCAL_DEFAULT_MODEL, cache_dir: str | None = None, threads: int | None = None):
        self.model = model
        # fastembed's own default is the system temp dir, which does not survive a reboot.
        self.cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "strict-memory-mcp", "fastembed")
        self.threads = threads
        self.dim = 0
        self._impl = None

    def _load(self):
        if self._impl is None:
            from fastembed import TextEmbedding  # imported here so the core package has no hard dependency

            self._impl = TextEmbedding(model_name=self.model, cache_dir=self.cache_dir, threads=self.threads)
        return self._impl

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = [[float(x) for x in v] for v in self._load().embed(texts)]
        if vectors:
            self.dim = len(vectors[0])
        return vectors


def local_available() -> bool:
    try:
        import fastembed  # noqa: F401
    except Exception:
        return False
    return True


def embedder_from_env(cfg) -> Embedder | None:
    """Pick a backend: ``local`` when fastembed is installed, else ``openai`` when a key exists, else none."""
    if getattr(cfg, "no_embed", False):
        return None
    backend = (getattr(cfg, "embed_backend", None) or os.environ.get("STRICT_MEMORY_EMBED_BACKEND", "auto")).lower()
    if backend not in BACKENDS:
        raise ValueError(f"embed backend must be one of {', '.join(BACKENDS)}")
    model = getattr(cfg, "embed_model", None) or os.environ.get("STRICT_MEMORY_EMBED_MODEL")
    api_key = os.environ.get("STRICT_MEMORY_EMBED_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if backend == "none":
        return None
    if backend == "auto":
        backend = "local" if local_available() else ("openai" if api_key else "none")
    if backend == "local":
        if not local_available():
            raise ValueError("embed backend 'local' needs fastembed: pip install 'strict-memory-mcp[local]'")
        return LocalEmbedder(model or LOCAL_DEFAULT_MODEL, cache_dir=os.environ.get("STRICT_MEMORY_EMBED_CACHE"))
    if backend == "openai":
        if not api_key:
            raise ValueError("embed backend 'openai' needs STRICT_MEMORY_EMBED_API_KEY or OPENAI_API_KEY")
        return OpenAICompatibleEmbedder(
            getattr(cfg, "embed_url", None) or os.environ.get("STRICT_MEMORY_EMBED_URL", "https://api.openai.com/v1"),
            api_key,
            model or OPENAI_DEFAULT_MODEL,
        )
    return None


def vector_blob(vector: list[float]) -> bytes:
    return array("f", vector).tobytes()


def blob_vector(blob: bytes) -> list[float]:
    return array("f", blob)
