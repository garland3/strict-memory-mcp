import json

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from strict_memory_mcp import server
from strict_memory_mcp.config import ServerConfig, set_config
from strict_memory_mcp.seed import SEED_TOPICS


@pytest.fixture(autouse=True)
def cfg(tmp_path):
    c = ServerConfig(db_path=tmp_path / "mt.db", multi_tenant=True)
    set_config(c)
    server.reset_store()
    server.register_tools(c)
    yield c
    server.reset_store()


def seed(user):
    for name, desc, just in [
        ("alpha-topic", "The first Greek letter and where it is used.", "First topic, nothing to compare with."),
        ("beta-topic", "Pre-release software builds and their test plans.", "alpha-topic is about the letter; this is about release engineering."),
        ("gamma-topic", "Radiation measurements from the lab detector.", "Unrelated to alpha-topic and beta-topic, which cover letters and releases."),
    ]:
        server.create_topic(name, desc, just, _atlas_user=user)


async def test_schema_carries_tenant_param():
    async with Client(server.mcp) as c:
        for t in await c.list_tools():
            props = t.input_schema["properties"]
            assert "_atlas_user" in props, t.name
            assert "do not supply" in props["_atlas_user"]["description"]
            assert "_atlas_user" not in t.input_schema.get("required", [])
    assert "Multi-tenant mode is on" in server.mcp.instructions


def test_missing_user_is_refused():
    with pytest.raises(ToolError, match="no _atlas_user was injected"):
        server.list_topics()
    with pytest.raises(ToolError, match="no _atlas_user was injected"):
        server.list_topics(_atlas_user="  ")


def test_tenants_do_not_see_each_other():
    seed("a@example.com")
    m = json.loads(server.write_memory("A private fact for tenant a only.", "b", ["alpha-topic", "beta-topic", "gamma-topic"], _atlas_user="a@example.com"))
    # A fresh tenant is auto-seeded with the starter catalog on first use — but
    # none of tenant a's custom topics or memories leak across the namespace.
    topics_b = json.loads(server.list_topics(_atlas_user="b@example.com"))
    assert {t["name"] for t in topics_b} == {name for name, _, _ in SEED_TOPICS}
    with pytest.raises(ToolError, match="does not exist"):
        server.read_memory(m["id"], _atlas_user="b@example.com")
    assert json.loads(server.search_memories("private", _atlas_user="b@example.com"))["results"] == []
    # same-named topics can exist independently per tenant
    seed("b@example.com")
    names_b = json.loads(server.list_topics(_atlas_user="b@example.com"))
    assert len(names_b) == len(SEED_TOPICS) + 3
    assert {"alpha-topic", "beta-topic", "gamma-topic"} <= {t["name"] for t in names_b}
