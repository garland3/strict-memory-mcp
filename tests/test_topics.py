"""Tests for suggest_topics and merge_topics (topic fragmentation fighters)."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from strict_memory_mcp import server
from strict_memory_mcp.config import ServerConfig, set_config
from strict_memory_mcp.store import Store, StoreError, fmt

NOW = datetime(2026, 9, 19, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "m.db")
    yield s
    s.close()


def seed_topics(store, tenant=""):
    store.create_topic(tenant, "atlas-deployment", "How the ATLAS app is deployed and run on the host.", "First topic; nothing exists yet.", NOW)
    store.create_topic(tenant, "network-ports", "Which process owns which TCP port on the host.", "Ports are a distinct concern from deployment steps.", NOW)
    store.create_topic(tenant, "kubernetes-cluster", "The local k3s cluster, its traefik ingress and workloads.", "Cluster internals are separate from the app and from ports.", NOW)
    store.create_topic(tenant, "user-preferences", "How the operator likes work done and reported.", "Person-level preferences, not infrastructure.", NOW)


def write(store, summary="Traefik hijacks host port 8080 including loopback.", topics=("atlas-deployment", "network-ports", "kubernetes-cluster"), **kw):
    kw.setdefault("now", NOW)
    return store.write_memory("", summary, kw.pop("body", "klipper-lb installs DNAT rules; any bind on 8080 receives nothing."), topics, **kw)


# --- suggest_topics --------------------------------------------------------


def test_suggest_ranks_the_obvious_topic_first(store):
    seed_topics(store)
    out = store.suggest_topics("", "Which TCP port does the ingress own?")
    assert out, "expected at least one suggestion"
    assert out[0]["name"] == "network-ports"
    assert 0 < out[0]["score"] <= 1
    assert out[0]["why"].startswith("shares words: ")
    assert out[0]["active_count"] == 0


def test_suggest_uses_both_signals(store):
    seed_topics(store)
    before = {s["name"]: s for s in store.suggest_topics("", "Traefik ingress port binding on the host.")}
    write(store)  # one active memory in three topics, mentioning traefik/port/bind
    after = {s["name"]: s for s in store.suggest_topics("", "Traefik ingress port binding on the host.")}
    for name in ("atlas-deployment", "network-ports", "kubernetes-cluster"):
        assert after[name]["score"] > before[name]["score"], name  # memory evidence lifts every topic it sits in
        assert "matching memories" in after[name]["why"]
    assert "shares words" in after["network-ports"]["why"]
    assert after["network-ports"]["active_count"] == 1
    assert all("user-preferences" != s["name"] for s in after.values())  # no overlap, no memories -> absent


def test_suggest_empty_tenant_and_stopword_text(store):
    seed_topics(store)
    assert store.suggest_topics("other-tenant", "Any text at all here.") == []
    assert store.suggest_topics("", "the a of and") == []  # nothing but stopwords


def test_suggest_respects_limit_and_order(store):
    seed_topics(store)
    out = store.suggest_topics("", "atlas deployment port cluster host", limit=2)
    assert [s["name"] for s in out] == ["atlas-deployment", "network-ports"]
    scores = [s["score"] for s in out]
    assert scores == sorted(scores, reverse=True)
    assert all(0 < s["score"] <= 1 for s in out)


# --- merge_topics ----------------------------------------------------------


def test_merge_moves_memberships_and_records_revisions(store):
    seed_topics(store)
    m1 = write(store)  # in network-ports and atlas-deployment already -> skipped
    m2 = write(store, summary="The operator schedules reboots on weeknights.", topics=("network-ports", "user-preferences"))
    m3 = write(store, summary="Both topics already cover this fact too.", topics=("network-ports", "atlas-deployment"))
    out = store.merge_topics("", "network-ports", "atlas-deployment", "ports are part of running the app", now=NOW)
    assert out == {"source": "network-ports", "target": "atlas-deployment", "moved": 1, "already_in_target": 2, "merged_at": fmt(NOW)}
    moved = store.read_memory("", m2["id"], now=NOW)
    assert moved["topics"] == ["atlas-deployment", "user-preferences"]  # still >= 2 topics
    assert moved["revision"] == 2
    rev = store.history("", m2["id"])[-1]
    assert rev["change_kind"] == "edit:topics"
    assert rev["note"] == "merged topic network-ports into atlas-deployment: ports are part of running the app"
    # skipped memories keep their memberships and revision count
    assert store.read_memory("", m1["id"], now=NOW)["revision"] == 1
    # a merged topic keeps no members: m3 was in both, so it is left in the target only
    assert store.read_memory("", m3["id"], now=NOW)["topics"] == ["atlas-deployment"]
    # FTS was refreshed: m2 no longer matches on the dead topic's name, while the skipped m3 still does
    assert [r["id"] for r in store.search_memories("", "network-ports", now=NOW)["results"]] == [m1["id"], m3["id"]]


def test_merge_hides_source_everywhere(store):
    seed_topics(store)
    write(store)
    write(store, summary="The operator schedules reboots on weeknights.", topics=("network-ports", "user-preferences"))
    assert [h["name"] for h in store.similar_topics("", "network-ports-2", "More port bookkeeping.")] == ["network-ports"]
    store.merge_topics("", "network-ports", "atlas-deployment", "ports are part of running the app", now=NOW)
    assert "network-ports" not in [t["name"] for t in store.list_topics("", now=NOW)]
    assert store.similar_topics("", "network-ports-2", "More port bookkeeping.") == []
    # writes naming the merged topic are rejected with a pointer to the successor
    with pytest.raises(StoreError, match="merged into 'atlas-deployment'"):
        store.write_memory("", "Filing under a merged topic must fail.", "body", ("network-ports", "user-preferences"), now=NOW)
    with pytest.raises(StoreError, match="merged into 'atlas-deployment'"):
        store.edit_memory("", 2, add_topics=["network-ports"], now=NOW)
    # the topic map omits the merged topic, as node and as edge endpoint
    g = store.graph("", now=NOW)
    assert "network-ports" not in {n["label"] for n in g["nodes"] if n["kind"] == "topic"}
    assert not [e for e in g["edges"] if "topic:network-ports" in (e["from"], e["to"])]


def test_merge_rejects_bad_inputs_and_repeat_merges(store):
    seed_topics(store)
    write(store)
    with pytest.raises(StoreError, match="at least 10"):
        store.merge_topics("", "network-ports", "atlas-deployment", "because", now=NOW)
    with pytest.raises(StoreError, match="into itself"):
        store.merge_topics("", "network-ports", "network-ports", "the same topic twice over", now=NOW)
    with pytest.raises(StoreError, match="source topic 'no-such-topic' does not exist"):
        store.merge_topics("", "no-such-topic", "atlas-deployment", "nothing to merge here really", now=NOW)
    with pytest.raises(StoreError, match="target topic 'no-such-topic' does not exist"):
        store.merge_topics("", "network-ports", "no-such-topic", "nothing to merge into here", now=NOW)
    store.merge_topics("", "network-ports", "atlas-deployment", "ports are part of running the app", now=NOW)
    with pytest.raises(StoreError, match="merged into 'atlas-deployment'"):
        store.merge_topics("", "network-ports", "user-preferences", "second merge of the same source", now=NOW)
    with pytest.raises(StoreError, match="merged into 'atlas-deployment'"):
        store.merge_topics("", "user-preferences", "network-ports", "the target is itself merged away", now=NOW)
    # the failed attempts changed nothing
    assert [t["name"] for t in store.list_topics("", now=NOW)] == ["atlas-deployment", "kubernetes-cluster", "user-preferences"]
    assert store.read_memory("", 1, now=NOW)["revision"] == 1


def test_migration_adds_merge_columns_to_existing_databases(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(
        """
        CREATE TABLE topics (
            id INTEGER PRIMARY KEY, tenant TEXT NOT NULL DEFAULT '', name TEXT NOT NULL, description TEXT NOT NULL,
            justification TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE (tenant, name)
        );
        """
    )
    old.execute(
        "INSERT INTO topics (tenant, name, description, justification, created_at)"
        " VALUES ('', 'legacy-topic', 'A topic from before merges existed.', 'Created by an older server version.', '2026-01-01T00:00:00Z')"
    )
    old.commit()
    old.close()
    s = Store(path)  # migration adds the merge columns to the pre-existing table
    assert [t["name"] for t in s.list_topics("")] == ["legacy-topic"]
    s.create_topic("", "fresh-start", "A topic created after the migration ran.", "Migration keeps old databases working.", NOW)
    s.merge_topics("", "legacy-topic", "fresh-start", "legacy and fresh are one concern", now=NOW)
    assert [t["name"] for t in s.list_topics("")] == ["fresh-start"]
    s.close()
    s2 = Store(path)  # reopening re-runs the migration; it must be idempotent
    assert [t["name"] for t in s2.list_topics("")] == ["fresh-start"]
    s2.close()


# --- tools -----------------------------------------------------------------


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


async def test_suggest_and_merge_over_client():
    seed()
    async with Client(server.mcp) as c:
        res = await c.call_tool("suggest_topics", {"text": "Greek letter usage in the docs."})
        assert json.loads(res.content[0].text)[0]["name"] == "alpha-topic"
        with pytest.raises(ToolError, match="at least 10"):
            await c.call_tool("merge_topics", {"source": "alpha-topic", "target": "beta-topic", "reason": "too short"})
        res = await c.call_tool("merge_topics", {"source": "alpha-topic", "target": "beta-topic", "reason": "alpha and beta cover one concern"})
        out = json.loads(res.content[0].text)
        assert out["moved"] == 0 and out["already_in_target"] == 0 and out["merged_at"]
        assert "alpha-topic" not in [t["name"] for t in json.loads(server.list_topics())]
        res = await c.call_tool("suggest_topics", {"text": "Greek letter usage in the docs."})
        assert [s["name"] for s in json.loads(res.content[0].text)] == []  # merged topic no longer suggested
        with pytest.raises(ToolError, match="merged into 'beta-topic'"):
            await c.call_tool("write_memory", {"summary": "Filing under a merged topic must fail.", "body": "b", "topics": ["alpha-topic", "gamma-topic"]})
        with pytest.raises(ToolError, match="merged into 'beta-topic'"):
            await c.call_tool("merge_topics", {"source": "alpha-topic", "target": "gamma-topic", "reason": "source is already merged away"})
        with pytest.raises(ToolError, match="merged into 'beta-topic'"):
            await c.call_tool("merge_topics", {"source": "gamma-topic", "target": "alpha-topic", "reason": "target is already merged away"})


def test_merge_keeps_membership_history(store):
    seed_topics(store)
    write(store, topics=("atlas-deployment", "network-ports"))
    later = NOW + timedelta(days=1)
    store.merge_topics("", "network-ports", "kubernetes-cluster", "ports are a cluster concern", now=later)
    assert store.read_memory("", 1)["topics"] == ["atlas-deployment", "kubernetes-cluster"]
    assert store.read_memory("", 1, as_of=fmt(NOW))["topics"] == ["atlas-deployment", "network-ports"]
    assert store.history("", 1)[-1]["topics"] == ["atlas-deployment", "kubernetes-cluster"]
