from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .config import ServerConfig, set_config
from .server import get_store, mcp, register_tools


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strict-memory-mcp",
        description="MCP server for strict, topic-governed durable memory (SQLite).",
    )
    default_db = os.environ.get("STRICT_MEMORY_DB", "~/ATLAS-GROUP/strict-memory-mcp/data/strict-memory.db")
    parser.add_argument("--db", type=Path, default=Path(default_db), help="SQLite file (created if missing)")
    parser.add_argument("--read-only", action="store_true", default=_env_bool("STRICT_MEMORY_READ_ONLY"),
                        help="Register only the read tools")
    parser.add_argument("--multi-tenant", action="store_true", default=_env_bool("STRICT_MEMORY_MULTI_TENANT"),
                        help="Namespace topics and memories per injected _atlas_user (ATLAS deployments)")
    parser.add_argument("--transport", choices=("stdio", "http"), default=os.environ.get("STRICT_MEMORY_TRANSPORT", "stdio"))
    parser.add_argument("--stdio", action="store_true", help="Shorthand for --transport stdio")
    parser.add_argument("--http", action="store_true", help="Shorthand for --transport http")
    parser.add_argument("--host", default=os.environ.get("STRICT_MEMORY_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("STRICT_MEMORY_PORT", "8104")))
    parser.add_argument("--list-tools", action="store_true", help="Print the registered tool names and exit")
    parser.add_argument("--tenant", default="", help="Tenant key for --seed / --import-basic-memory (e.g. the ATLAS identity)")
    parser.add_argument("--seed", action="store_true",
                        help="Seed the starter topic catalog for --tenant, print counts as JSON and exit")
    parser.add_argument("--import-basic-memory", type=Path, default=None, metavar="DIR",
                        help="Import basic-memory notes from DIR for --tenant, print counts as JSON and exit")
    parser.add_argument("--embed-backend", choices=("auto", "local", "openai", "none"),
                        default=os.environ.get("STRICT_MEMORY_EMBED_BACKEND", "auto"),
                        help="auto: local (fastembed on CPU) if installed, else openai if a key is set, else none")
    parser.add_argument("--embed-url", default=os.environ.get("STRICT_MEMORY_EMBED_URL"), help="OpenAI-compatible embedding API base URL")
    parser.add_argument("--embed-model", default=os.environ.get("STRICT_MEMORY_EMBED_MODEL"), help="Embedding model name")
    parser.add_argument(
        "--no-embed", action="store_true", default=_env_bool("STRICT_MEMORY_NO_EMBED"), help="Disable semantic embedding retrieval"
    )
    parser.add_argument("--backfill-embeddings", action="store_true", help="Embed existing memories and exit")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    transport = "http" if args.http else ("stdio" if args.stdio else args.transport)
    if args.multi_tenant and transport == "http":
        # _atlas_user is an injected parameter, not authentication: it is only
        # safe when the sole client is the trusted backend that spawned us.
        parser.error("--multi-tenant requires the stdio transport (the injected _atlas_user is not an auth boundary over HTTP)")
    cfg = ServerConfig(
        db_path=args.db.expanduser().resolve(),
        read_only=args.read_only,
        multi_tenant=args.multi_tenant,
        host=args.host,
        port=args.port,
        embed_backend=args.embed_backend,
        embed_url=args.embed_url,
        embed_model=args.embed_model,
        no_embed=args.no_embed,
    )
    set_config(cfg)
    register_tools(cfg)
    if args.backfill_embeddings:
        print(get_store().backfill_embeddings())
        return
    if args.list_tools:
        import asyncio

        from fastmcp import Client

        async def _names() -> list[str]:
            async with Client(mcp) as client:
                return sorted(t.name for t in await client.list_tools())

        print("\n".join(asyncio.run(_names())))
        return
    tenant = args.tenant.strip().lower()
    if args.seed:
        import json

        from .seed import ensure_seeded

        print(json.dumps({"topics_created": ensure_seeded(get_store(), tenant)}))
        return
    if args.import_basic_memory is not None:
        import json

        from .importer import import_basic_memory

        print(json.dumps(import_basic_memory(get_store(), tenant, args.import_basic_memory)))
        return
    if transport == "http":
        mcp.run(transport="http", host=cfg.host, port=cfg.port)
    else:
        mcp.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main(sys.argv[1:])
