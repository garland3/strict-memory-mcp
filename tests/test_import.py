import json
import subprocess
import sys

import pytest
from fastmcp import Client

from strict_memory_mcp import server
from strict_memory_mcp.config import ServerConfig, set_config
from strict_memory_mcp.importer import TAG_MAP, import_basic_memory, summary_for, topics_for
from strict_memory_mcp.seed import SEED_TOPICS, ensure_seeded
from strict_memory_mcp.store import (
    TOPIC_DESCRIPTION_MAX,
    TOPIC_DESCRIPTION_MIN,
    TOPIC_JUSTIFICATION_MIN,
    Store,
    validate_topic_name,
)


def _note(front: list[str], body: str) -> str:
    return "---\n" + "\n".join(front) + "\n---\n\n" + body + "\n"


def make_tree(base):
    """Five notes: never-expires, past expiry, future expiry, title-fallback summary, one in .trash."""
    (base / "guidelines").mkdir(parents=True)
    (base / "scratch").mkdir(parents=True)
    (base / "people").mkdir()
    (base / "workflows").mkdir()
    (base / ".trash" / "20260101" / "scratch").mkdir(parents=True)
    (base / "guidelines" / "tea-brewing.md").write_text(
        _note(
            [
                "title: Tea brewing preference",
                "tags:",
                "- preference",
                "- kitchen",
                "created: '2026-08-01T10:00:00Z'",
                "updated: '2026-08-02T10:00:00Z'",
                "expires: never",
            ],
            "The user brews black tea for exactly four minutes every morning. Honey goes in afterwards.",
        ),
        encoding="utf-8",
    )
    (base / "scratch" / "cluster-state.md").write_text(
        _note(
            [
                "title: Cluster state snapshot",
                "tags:",
                "- k3s",
                "- kubectl",
                "created: '2026-08-05T09:00:00Z'",
                "updated: '2026-08-05T09:00:00Z'",
                "expires: '2026-08-10T09:00:00Z'",
            ],
            "Local kubectl access to the consult cluster was confirmed and two workloads were running.",
        ),
        encoding="utf-8",
    )
    (base / "people" / "adam-hooker.md").write_text(
        _note(
            [
                "title: Adam Hooker",
                "tags:",
                "- person",
                "- eigenatom",
                "created: '2026-08-15T11:30:00Z'",
                "updated: '2026-08-15T11:30:00Z'",
                "expires: '2030-01-01T00:00:00Z'",
            ],
            "Adam Hooker handles the business side of the Eigen Atom venture while the user prefers the technical side.",
        ),
        encoding="utf-8",
    )
    (base / "workflows" / "worktree-launch.md").write_text(
        _note(
            [
                "title: Applying the atlas worktree launch habit",
                "tags:",
                "- worktree",
                "created: '2026-08-20T14:00:00Z'",
                "updated: '2026-08-20T14:00:00Z'",
                "expires: never",
            ],
            "- Launch from a worktree when the tree is dirty\n- Never commit on a borrowed checkout\n",
        ),
        encoding="utf-8",
    )
    (base / ".trash" / "20260101" / "scratch" / "abandoned.md").write_text(
        _note(
            ["title: Abandoned draft", "tags:", "- scratch", "created: '2026-07-01T00:00:00Z'", "expires: never"],
            "This draft was thrown away and must never be imported anywhere.",
        ),
        encoding="utf-8",
    )
    return base


def _read_all(store: Store, tenant: str) -> dict[str, dict]:
    out = {}
    for mid in range(1, 10):
        try:
            m = store.read_memory(tenant, mid)
        except Exception:
            continue
        marker = m["body"].split("\n", 1)[0]
        out[marker] = m
    return out


def test_import_counts_summaries_topics_and_idempotence(tmp_path):
    store = Store(tmp_path / "m.db")
    tree = tmp_path / "bm"
    make_tree(tree)
    res = import_basic_memory(store, "someone@example.com", tree)
    assert res["failed"] == []
    assert res["imported"] == 4 and res["skipped"] == 0
    mems = _read_all(store, "someone@example.com")
    assert len(mems) == 4
    assert all(len(m["topics"]) >= 2 for m in mems.values())
    tea = mems["<!-- source: basic-memory/guidelines/tea-brewing.md -->"]
    assert tea["summary"] == "The user brews black tea for exactly four minutes every morning."
    assert tea["created_at"] == "2026-08-01T10:00:00Z"
    assert tea["expires_at"] is None  # expires: never
    assert set(tea["topics"]) == {"user-preferences", "scratch-observations"}
    cluster = mems["<!-- source: basic-memory/scratch/cluster-state.md -->"]
    assert cluster["status"] == "expired"
    assert set(cluster["topics"]) == {"kubernetes-operations", "scratch-observations"}
    adam = mems["<!-- source: basic-memory/people/adam-hooker.md -->"]
    assert adam["status"] == "active"
    assert set(adam["topics"]) == {"personal-people", "eigenatom"}
    worktree = mems["<!-- source: basic-memory/workflows/worktree-launch.md -->"]
    assert worktree["summary"] == "Applying the atlas worktree launch habit."  # title fallback
    assert set(worktree["topics"]) == {"github-and-git", "subagent-workflows"}
    # no .trash note came through
    assert not any("abandoned" in marker for marker in mems)
    again = import_basic_memory(store, "someone@example.com", tree)
    assert again == {"imported": 0, "skipped": 4, "failed": []}


def test_import_dry_run_writes_nothing(tmp_path):
    store = Store(tmp_path / "m.db")
    tree = tmp_path / "bm"
    make_tree(tree)
    res = import_basic_memory(store, "", tree, dry_run=True)
    assert res["imported"] == 4 and res["failed"] == []
    assert store.list_topics("") == []
    assert store.search_memories("")["results"] == []


def test_seed_catalog_is_well_formed():
    for name, description, justification in SEED_TOPICS:
        assert validate_topic_name(name) == name
        assert TOPIC_DESCRIPTION_MIN <= len(description) <= TOPIC_DESCRIPTION_MAX
        assert justification.startswith("seed catalog:") and len(justification) >= TOPIC_JUSTIFICATION_MIN
    assert {t for t in TAG_MAP.values() if t} <= {name for name, _, _ in SEED_TOPICS}
    assert set(topics_for("unknown-folder", [])) == {"scratch-observations"}


def test_summary_for_falls_back_to_title():
    # First sentence fails validation (no terminator), so the title becomes the summary.
    assert summary_for("A short note title", "no terminator at all") == "A short note title."
    # A bullet-list body has no sentence terminator, so the title wins here too.
    assert summary_for("Neat title here", "- first bullet without a period\n- second bullet") == "Neat title here."
    assert summary_for("Fine body", "This first sentence is a perfectly valid summary. More text.") == (
        "This first sentence is a perfectly valid summary."
    )


def test_ensure_seeded_is_idempotent(tmp_path):
    store = Store(tmp_path / "m.db")
    assert ensure_seeded(store, "t1") == len(SEED_TOPICS)
    assert ensure_seeded(store, "t1") == 0
    assert {t["name"] for t in store.list_topics("t1")} == {name for name, _, _ in SEED_TOPICS}


def test_has_body_prefix_escapes_like_wildcards(tmp_path):
    store = Store(tmp_path / "m.db")
    ensure_seeded(store, "")
    store.write_memory(
        "", "Body text with wildcard chars is stored here.", "data_100%_check start\nmore", ["scratch-observations", "journal-notes"], now=None
    )
    assert store.has_body_prefix("", "data_100%") is True
    assert store.has_body_prefix("", "data_100x") is False
    assert store.has_body_prefix("", "data_1") is True
    assert store.has_body_prefix("other-tenant", "data_100%") is False


@pytest.fixture
def hook_cfg(tmp_path):
    c = ServerConfig(db_path=tmp_path / "hook.db", read_only=False, multi_tenant=False)
    set_config(c)
    server.reset_store()
    server.register_tools(c)
    yield c
    server.reset_store()


async def test_server_seeds_cold_start_on_first_use(hook_cfg):
    async with Client(server.mcp) as client:
        topics = json.loads((await client.call_tool("list_topics", {})).content[0].text)
        assert {t["name"] for t in topics} == {name for name, _, _ in SEED_TOPICS}
        res = json.loads(
            (
                await client.call_tool(
                    "write_memory",
                    {
                        "summary": "The very first write works with seed topics only.",
                        "body": "It succeeded without any create_topic call.",
                        "topics": ["scratch-observations", "journal-notes"],
                    },
                )
            ).content[0].text
        )
        assert res["id"] == 1
        again = json.loads((await client.call_tool("list_topics", {})).content[0].text)
        assert len(again) == len(SEED_TOPICS)


async def test_server_seeds_per_tenant_in_multi_tenant_mode(tmp_path):
    c = ServerConfig(db_path=tmp_path / "mt.db", read_only=False, multi_tenant=True)
    set_config(c)
    server.reset_store()
    server.register_tools(c)
    try:
        async with Client(server.mcp) as client:
            topics = json.loads(
                (await client.call_tool("list_topics", {"_atlas_user": "Garland3@Gmail.com"})).content[0].text
            )
            assert {t["name"] for t in topics} == {name for name, _, _ in SEED_TOPICS}
            res = json.loads(
                (
                    await client.call_tool(
                        "write_memory",
                        {
                            "summary": "A per-tenant seed worked on the first write.",
                            "body": "The injected identity seeded its own catalog.",
                            "topics": ["scratch-observations", "github-and-git"],
                            "_atlas_user": "Garland3@Gmail.com",
                        },
                    )
                ).content[0].text
            )
            assert res["id"] == 1
            other = json.loads((await client.call_tool("search_memories", {"_atlas_user": "nobody@else.com"})).content[0].text)
            assert other["results"] == []
    finally:
        server.reset_store()


def test_cli_seed_and_import_flags(tmp_path):
    tree = tmp_path / "bm"
    make_tree(tree)
    db = tmp_path / "cli.db"

    def run(*extra: str) -> dict:
        out = subprocess.run(
            [sys.executable, "-m", "strict_memory_mcp", "--db", str(db), "--tenant", "garland3@gmail.com", *extra],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(out.stdout)

    assert run("--seed") == {"topics_created": len(SEED_TOPICS)}
    first = run("--import-basic-memory", str(tree))
    assert first["imported"] == 4 and first["skipped"] == 0 and first["failed"] == []
    second = run("--import-basic-memory", str(tree))
    assert second == {"imported": 0, "skipped": 4, "failed": []}
