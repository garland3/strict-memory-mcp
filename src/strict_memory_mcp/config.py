from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ServerConfig:
    """Runtime settings. Set once by ``__main__`` (or a test) and read by the server."""

    db_path: Path
    read_only: bool = False
    multi_tenant: bool = False
    host: str = "127.0.0.1"
    port: int = 8104
    embed_backend: str | None = None  # auto | local | openai | none
    embed_url: str | None = None
    embed_model: str | None = None
    no_embed: bool = False


_config: ServerConfig | None = None


def set_config(cfg: ServerConfig) -> None:
    global _config
    _config = cfg


def is_configured() -> bool:
    return _config is not None


def get_config() -> ServerConfig:
    if _config is None:
        # Import-time default so the module can be inspected without a CLI run.
        # __main__ always overrides this before serving requests.
        return ServerConfig(db_path=Path("strict-memory.db").resolve())
    return _config
