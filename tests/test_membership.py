"""Versioned topic membership: as_of reads, current-time filters and the legacy migration."""

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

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


def write(store, **kw):
    kw.setdefault("now", NOW)
    return store.write_memory(
        "",
        kw.pop("summary", "Traefik hijacks host port 8080 including loopback."),
        kw.pop("body", "klipper-lb installs DNAT rules; any bind on 8080 receives nothing."),
        kw.pop("topics", ("atlas-deployment", "network-ports", "kubernetes-cluster")),
        **kw,
    )


def memberships(store, memory_id=1):
    return [
        (r["name"], r["added_at"], r["removed_at"])
        for r in store.conn.execute(
            "SELECT t.name, mt.added_at, mt.removed_at FROM memory_topics mt JOIN topics t ON t.id = mt.topic_id"
            " WHERE mt.memory_id = ? ORDER BY t.name, mt.added_at",
            (memory_id,),
        )
    ]


# --- membership rows are dated ---------------------------------------------


def test_write_stamps_added_at(store):
    seed_topics(store)
    write(store)
    rows = memberships(store)
    assert len(rows) == 3
    assert all(added == fmt(NOW) and removed is None for _, added, removed in rows)


# --- as_of reconstructs membership -----------------------------------------


def test_read_topics_follow_as_of(store):
    seed_topics(store)
    write(store)
    store.edit_memory("", 1, add_topics=["user-preferences"], remove_topics=["network-ports"], now=NOW + timedelta(days=5))
    before = store.read_memory("", 1, as_of=fmt(NOW + timedelta(days=2)), now=NOW + timedelta(days=6))
    assert before["topics"] == ["atlas-deployment", "kubernetes-cluster", "network-ports"]
    edge = store.read_memory("", 1, as_of=fmt(NOW + timedelta(days=5)), now=NOW + timedelta(days=6))
    assert edge["topics"] == ["atlas-deployment", "kubernetes-cluster", "user-preferences"]
    after = store.read_memory("", 1, now=NOW + timedelta(days=6))
    assert after["topics"] == ["atlas-deployment", "kubernetes-cluster", "user-preferences"]


def test_search_briefs_report_topics_as_of(store):
    seed_topics(store)
    write(store)
    store.edit_memory("", 1, add_topics=["user-preferences"], remove_topics=["network-ports"], now=NOW + timedelta(days=5))
    old = store.search_memories("", as_of=fmt(NOW + timedelta(days=2)), now=NOW + timedelta(days=6))
    assert old["results"][0]["topics"] == ["atlas-deployment", "kubernetes-cluster", "network-ports"]
    new = store.search_memories("", now=NOW + timedelta(days=6))
    assert new["results"][0]["topics"] == ["atlas-deployment", "kubernetes-cluster", "user-preferences"]


def test_readd_after_remove_and_history_shows_it(store):
    seed_topics(store)
    write(store)
    store.edit_memory("", 1, remove_topics=["network-ports"], now=NOW + timedelta(days=1))
    gone = store.read_memory("", 1, as_of=fmt(NOW + timedelta(days=2)), now=NOW + timedelta(days=4))
    assert gone["topics"] == ["atlas-deployment", "kubernetes-cluster"]
    store.edit_memory("", 1, add_topics=["network-ports"], now=NOW + timedelta(days=3))
    back = store.read_memory("", 1, now=NOW + timedelta(days=4))
    assert back["topics"] == ["atlas-deployment", "kubernetes-cluster", "network-ports"]
    # the closed row keeps its dates and the re-add appends a new one
    assert memberships(store) == [
        ("atlas-deployment", fmt(NOW), None),
        ("kubernetes-cluster", fmt(NOW), None),
        ("network-ports", fmt(NOW), fmt(NOW + timedelta(days=1))),
        ("network-ports", fmt(NOW + timedelta(days=3)), None),
    ]
    hist = store.history("", 1)
    assert [h["change_kind"] for h in hist] == ["create", "edit:topics", "edit:topics"]
    assert hist[1]["topics"] == ["atlas-deployment", "kubernetes-cluster"]
    assert hist[2]["topics"] == ["atlas-deployment", "kubernetes-cluster", "network-ports"]


def test_remove_then_readd_in_one_call_is_a_noop(store):
    seed_topics(store)
    write(store)
    m = store.edit_memory("", 1, add_topics=["network-ports"], remove_topics=["network-ports"], now=NOW + timedelta(days=1))
    assert m["topics"] == ["atlas-deployment", "kubernetes-cluster", "network-ports"]
    assert all(removed is None for _, _, removed in memberships(store))  # no row churned
    hist = store.history("", 1)
    assert [h["change_kind"] for h in hist] == ["create", "edit:topics"]
    assert hist[-1]["topics"] == ["atlas-deployment", "kubernetes-cluster", "network-ports"]


# --- current-time semantics for the live views ------------------------------


def test_topic_filter_uses_current_membership(store):
    seed_topics(store)
    write(store)
    store.edit_memory("", 1, add_topics=["user-preferences"], remove_topics=["network-ports"], now=NOW + timedelta(days=5))
    hits = store.search_memories("", topics=["user-preferences"], as_of=fmt(NOW + timedelta(days=2)), now=NOW + timedelta(days=6))
    assert [r["id"] for r in hits["results"]] == [1]  # current member, even though not one at as_of
    assert hits["results"][0]["topics"] == ["atlas-deployment", "kubernetes-cluster", "network-ports"]  # brief still rewinds
    assert store.search_memories("", topics=["network-ports"], now=NOW + timedelta(days=6))["results"] == []


def test_list_topics_counts_ignore_removed_rows(store):
    seed_topics(store)
    write(store)
    store.edit_memory("", 1, remove_topics=["network-ports"], add_topics=["user-preferences"], now=NOW + timedelta(days=1))
    topics = {t["name"]: t for t in store.list_topics("", now=NOW + timedelta(days=2))}
    assert topics["network-ports"]["memory_count"] == 0
    assert topics["network-ports"]["active_count"] == 0
    assert topics["user-preferences"]["memory_count"] == 1
    assert topics["atlas-deployment"]["memory_count"] == 1


def test_graph_uses_current_membership(store):
    seed_topics(store)
    write(store)
    store.edit_memory("", 1, remove_topics=["network-ports"], now=NOW + timedelta(days=1))
    g = store.graph("", now=NOW + timedelta(days=2))
    weights = {(e["from"], e["to"]): e["weight"] for e in g["edges"]}
    assert ("topic:atlas-deployment", "topic:network-ports") not in weights
    assert ("topic:atlas-deployment", "topic:kubernetes-cluster") in weights
    gh = store.graph("", topic="network-ports", now=NOW + timedelta(days=2))
    assert not [n for n in gh["nodes"] if n["kind"] == "memory"]


def test_min_topics_check_counts_current_members_only(store):
    seed_topics(store)
    write(store)
    store.edit_memory("", 1, remove_topics=["network-ports"], now=NOW + timedelta(days=1))
    with pytest.raises(StoreError, match="at least 2"):
        store.edit_memory("", 1, remove_topics=["atlas-deployment", "kubernetes-cluster"], now=NOW + timedelta(days=2))


# --- migration from the pre-versioning schema -------------------------------

_OLD_DDL = """
CREATE TABLE topics (
    id            INTEGER PRIMARY KEY,
    tenant        TEXT NOT NULL DEFAULT '',
    name          TEXT NOT NULL,
    description   TEXT NOT NULL,
    justification TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    UNIQUE (tenant, name)
);
CREATE TABLE memories (
    id                  INTEGER PRIMARY KEY,
    tenant              TEXT NOT NULL DEFAULT '',
    summary             TEXT NOT NULL,
    body                TEXT NOT NULL,
    confidence          TEXT NOT NULL DEFAULT 'stated',
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    expires_at          TEXT,
    invalidated_at      TEXT,
    invalidation_reason TEXT,
    superseded_by       INTEGER REFERENCES memories(id),
    revision            INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE memory_topics (
    memory_id INTEGER NOT NULL REFERENCES memories(id),
    topic_id  INTEGER NOT NULL REFERENCES topics(id),
    PRIMARY KEY (memory_id, topic_id)
);
CREATE TABLE memory_revisions (
    id          INTEGER PRIMARY KEY,
    memory_id   INTEGER NOT NULL REFERENCES memories(id),
    revision    INTEGER NOT NULL,
    change_kind TEXT NOT NULL,
    note        TEXT,
    summary     TEXT NOT NULL,
    body        TEXT NOT NULL,
    expires_at  TEXT,
    changed_at  TEXT NOT NULL
);
"""


def test_migration_preserves_pre_versioning_data(tmp_path):
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(_OLD_DDL)
    created = "2026-09-18T12:00:00Z"
    conn.execute(
        "INSERT INTO topics (tenant, name, description, justification, created_at) VALUES"
        " ('', 'atlas-deployment', 'How the ATLAS app is deployed and run on the host.', 'First topic; nothing exists yet.', ?),"
        " ('', 'network-ports', 'Which process owns which TCP port on the host.', 'Ports are a distinct concern from deployment steps.', ?),"
        " ('', 'kubernetes-cluster', 'The local k3s cluster and its workloads.', 'Cluster internals are separate from the app and ports.', ?)",
        (created, created, created),
    )
    conn.execute(
        "INSERT INTO memories (summary, body, created_at, updated_at) VALUES"
        " ('Traefik hijacks host port 8080 including loopback.', 'klipper-lb installs DNAT rules.', ?, ?)",
        (created, created),
    )
    conn.execute("INSERT INTO memory_topics (memory_id, topic_id) VALUES (1, 1), (1, 2), (1, 3)")
    conn.execute(
        "INSERT INTO memory_revisions (memory_id, revision, change_kind, summary, body, changed_at)"
        " VALUES (1, 1, 'create', 'Traefik hijacks host port 8080 including loopback.', 'klipper-lb installs DNAT rules.', ?)",
        (created,),
    )
    conn.commit()
    conn.close()

    s = Store(db)
    assert s.read_memory("", 1)["topics"] == ["atlas-deployment", "kubernetes-cluster", "network-ports"]
    assert memberships(s) == [
        ("atlas-deployment", created, None),
        ("kubernetes-cluster", created, None),
        ("network-ports", created, None),
    ]
    # the legacy revision row had no topics recorded; it reads back as an empty list
    assert s.history("", 1)[0]["topics"] == []
    # and the migrated store keeps versioning membership from here on
    later = NOW + timedelta(days=5)
    s.edit_memory("", 1, remove_topics=["network-ports"], now=later)
    assert memberships(s) == [
        ("atlas-deployment", created, None),
        ("kubernetes-cluster", created, None),
        ("network-ports", created, fmt(later)),
    ]
    assert s.history("", 1)[-1]["topics"] == ["atlas-deployment", "kubernetes-cluster"]
    s.close()
