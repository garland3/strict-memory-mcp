import json

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from strict_memory_mcp import server
from strict_memory_mcp.config import ServerConfig, set_config


@pytest.fixture(autouse=True)
def cfg(tmp_path):
    c = ServerConfig(db_path=tmp_path / "t.db", read_only=False, multi_tenant=False)
    set_config(c)
    server.reset_store()
    server.register_tools(c)
    yield c
    server.reset_store()


def seed():
    server.create_topic("alpha-topic", "The first Greek letter and where it is used.", "First topic, nothing to compare with.")
    server.create_topic("beta-topic", "Pre-release software builds and their test plans.", "alpha-topic is about the letter; this is about release engineering.")
    server.create_topic("gamma-topic", "Radiation measurements from the lab detector.", "Unrelated to alpha-topic and beta-topic, which cover letters and releases.")


def test_end_to_end_flow():
    seed()
    m = json.loads(server.write_memory("Alpha depends on beta at runtime.", "details", ["alpha-topic", "beta-topic", "gamma-topic"], expires_at="30d"))
    assert m["id"] == 1 and m["expires_at"]
    hit = json.loads(server.search_memories("alpha beta"))
    assert hit["results"][0]["id"] == 1
    server.edit_memory(1, old="details", new="more details", note="expanded")
    server.append_memory(1, "and an appendix")
    body = json.loads(server.read_memory(1, include_history=True))
    assert body["body"] == "more details\n\nand an appendix"
    assert [h["change_kind"] for h in body["history"]] == ["create", "edit:body", "append"]
    m2 = json.loads(server.write_memory("Alpha no longer depends on beta.", "changed", ["alpha-topic", "beta-topic", "gamma-topic"], links=["contradicts:1"]))
    server.invalidate_memory(1, "superseded after the refactor", superseded_by=m2["id"])
    assert [r["id"] for r in json.loads(server.search_memories())["results"]] == [2]
    default = json.loads(server.memory_graph(memory_id=2))
    assert {n["id"] for n in default["nodes"] if n["kind"] == "memory"} == {"m2"}  # invalidated neighbour hidden
    graph = json.loads(server.memory_graph(memory_id=2, include_inactive=True))
    assert {e["relation"] for e in graph["edges"] if e["from"] == "m2" and e["to"] == "m1"} == {"contradicts", "supersedes"}
    assert json.loads(server.expiring_memories("60d")) == []  # m1 is invalidated, m2 has no expiry


def test_policy_errors_become_tool_errors():
    seed()
    with pytest.raises(ToolError, match="at least 2"):
        server.write_memory("Only one topic is not enough here.", "b", ["alpha-topic"])
    with pytest.raises(ToolError, match="one complete sentence"):
        server.write_memory("no period at the end here", "b", ["alpha-topic", "beta-topic", "gamma-topic"])
    with pytest.raises(ToolError, match="looks close"):
        server.create_topic("alpha-topics", "The first Greek letter and where it is used.", "I want a second alpha bucket.")
    with pytest.raises(ToolError, match="relation:id"):
        server.write_memory("Links must be well formed to pass.", "b", ["alpha-topic", "beta-topic", "gamma-topic"], links=["bogus"])


async def test_schema_has_no_tenant_param_in_single_tenant_mode():
    async with Client(server.mcp) as c:
        tools = {t.name: t for t in await c.list_tools()}
        assert set(tools) == {
            "list_topics", "suggest_topics", "create_topic", "merge_topics", "write_memory", "read_memory",
            "search_memories", "edit_memory", "append_memory", "invalidate_memory", "link_memories",
            "expiring_memories", "memory_graph",
        }
        for t in tools.values():
            assert "_atlas_user" not in t.input_schema.get("properties", {}), t.name
        assert tools["write_memory"].input_schema["required"] == ["summary", "body", "topics"]


async def test_tools_over_client_round_trip():
    seed()
    async with Client(server.mcp) as c:
        res = await c.call_tool("write_memory", {"summary": "Round trips through the client work.", "body": "b", "topics": ["alpha-topic", "beta-topic", "gamma-topic"]})
        assert json.loads(res.content[0].text)["id"] == 1
        res = await c.call_tool("search_memories", {"query": "round trip"})
        assert json.loads(res.content[0].text)["results"][0]["id"] == 1
        with pytest.raises(ToolError, match="does not exist"):
            await c.call_tool("read_memory", {"memory_id": 9})


async def test_read_only_registers_only_readers(cfg):
    cfg.read_only = True
    server.register_tools(cfg)
    async with Client(server.mcp) as c:
        assert {t.name for t in await c.list_tools()} == {"list_topics", "suggest_topics", "read_memory", "search_memories", "expiring_memories", "memory_graph"}


def test_instructions_prime_topics():
    assert "No topics yet" in server.mcp.instructions
    seed()
    server.register_tools()
    assert "alpha-topic: The first Greek letter and where it is used." in server.mcp.instructions


def test_import_does_not_create_a_database(tmp_path, monkeypatch):
    import importlib
    import subprocess
    import sys

    cwd = tmp_path / "import-cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    subprocess.run([sys.executable, "-c", "import strict_memory_mcp.server"], check=True, cwd=cwd)
    assert not list(cwd.glob("*.db")), "importing the server must not create strict-memory.db in cwd"
    importlib.import_module("strict_memory_mcp.server")
