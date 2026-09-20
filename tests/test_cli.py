import subprocess
import sys


def test_list_tools(tmp_path):
    out = subprocess.run(
        [sys.executable, "-m", "strict_memory_mcp", "--db", str(tmp_path / "c.db"), "--list-tools"],
        check=True, capture_output=True, text=True,
    ).stdout.split()
    assert "write_memory" in out and "memory_graph" in out
    assert (tmp_path / "c.db").exists()


def test_stdio_handshake(tmp_path):
    import asyncio

    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    async def run():
        transport = StdioTransport(command=sys.executable, args=["-m", "strict_memory_mcp", "--stdio", "--db", str(tmp_path / "s.db")])
        async with Client(transport) as c:
            return sorted(t.name for t in await c.list_tools())

    names = asyncio.run(run())
    assert "search_memories" in names and len(names) == 13


def test_multi_tenant_refuses_http(tmp_path):
    res = subprocess.run(
        [sys.executable, "-m", "strict_memory_mcp", "--db", str(tmp_path / "c.db"), "--multi-tenant", "--http", "--port", "0"],
        capture_output=True, text=True,
    )
    assert res.returncode == 2
    assert "requires the stdio transport" in res.stderr
