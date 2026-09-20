from datetime import datetime, timedelta, timezone

import pytest

from strict_memory_mcp.store import Store, StoreError, fmt, fts_query, parse_expiry, validate_summary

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


# --- validation ------------------------------------------------------------


def test_summary_must_be_one_sentence():
    assert validate_summary("  Port 8080  is taken by Traefik. ") == "Port 8080 is taken by Traefik."
    with pytest.raises(StoreError, match="one complete sentence"):
        validate_summary("Port 8080 is taken by Traefik")
    with pytest.raises(StoreError, match="exactly one sentence"):
        validate_summary("Port 8080 is taken. Use 8104 instead.")
    with pytest.raises(StoreError, match="too short"):
        validate_summary("Short.")
    with pytest.raises(StoreError, match="too long"):
        validate_summary("x" * 300 + ".")


def test_summary_allows_abbreviations_and_numbers():
    assert validate_summary("ATLAS runs v2.3 on port 8090 since 2026.")
    assert validate_summary("Use loopback ports, e.g. 8104, for new servers.")
    assert validate_summary("J. Smith owns the deploy on this host.")
    with pytest.raises(StoreError, match="exactly one sentence"):
        validate_summary("A sufficiently long fact here. another sentence follows.")


def test_parse_expiry_relative_and_absolute():
    assert parse_expiry("7d", NOW) == fmt(NOW + timedelta(days=7))
    assert parse_expiry("12h", NOW) == fmt(NOW + timedelta(hours=12))
    assert parse_expiry("2026-12-31", NOW) == "2026-12-31T00:00:00Z"
    assert parse_expiry("never", NOW) is None
    assert parse_expiry(None, NOW) is None
    with pytest.raises(StoreError, match="not in the future"):
        parse_expiry("2020-01-01", NOW)
    with pytest.raises(StoreError, match="could not parse"):
        parse_expiry("next tuesday", NOW)


def test_fts_query_is_forgiving():
    assert fts_query("what is the traefik port?") == '"traefik"* OR "port"*'
    assert fts_query('"exact phrase" plus word') == '"exact phrase" OR "plus"* OR "word"*'
    assert fts_query("the a of") == ""


# --- topics ----------------------------------------------------------------


def test_create_topic_validates(store):
    with pytest.raises(StoreError, match="invalid"):
        store.create_topic("", "Bad Name!", "A perfectly fine description here.", "A perfectly fine justification here.", NOW)
    with pytest.raises(StoreError, match="description"):
        store.create_topic("", "good-name", "short", "A perfectly fine justification here.", NOW)
    with pytest.raises(StoreError, match="justification"):
        store.create_topic("", "good-name", "A perfectly fine description here.", "meh", NOW)


def test_create_topic_rejects_exact_duplicate(store):
    seed_topics(store)
    with pytest.raises(StoreError, match="already exists"):
        store.create_topic("", "Atlas-Deployment", "Something else entirely here.", "Because I forgot it existed already.", NOW)


def test_create_topic_rejects_near_duplicate_unless_named(store):
    seed_topics(store)
    with pytest.raises(StoreError, match="looks close to existing topic.*'network-ports'"):
        store.create_topic("", "network-port-map", "Which port belongs to which service.", "A fresh topic for the port table.", NOW)
    out = store.create_topic(
        "",
        "network-port-map",
        "Which port belongs to which service.",
        "network-ports holds ownership facts; this holds the rendered table snapshots used in docs.",
        NOW,
    )
    assert out["name"] == "network-port-map"
    assert "network-ports" in out["compared_against"]


def test_empty_topics_count_zero(store):
    seed_topics(store)
    assert {t["memory_count"] for t in store.list_topics("")} == {0}
    assert {t["active_count"] for t in store.list_topics("")} == {0}


def test_list_topics_counts(store):
    seed_topics(store)
    write(store)
    write(store, summary="ATLAS listens on 8090 as a user service.", expires_at="1d")
    topics = {t["name"]: t for t in store.list_topics("", now=NOW)}
    assert topics["network-ports"]["memory_count"] == 2
    assert topics["network-ports"]["active_count"] == 2
    later = store.list_topics("", now=NOW + timedelta(days=2))
    assert {t["name"]: t["active_count"] for t in later}["network-ports"] == 1
    assert [t["name"] for t in store.list_topics("", query="kube")] == ["kubernetes-cluster"]


# --- memories --------------------------------------------------------------


def test_write_requires_three_existing_topics(store):
    seed_topics(store)
    with pytest.raises(StoreError, match="at least 3"):
        write(store, topics=("atlas-deployment", "network-ports"))
    with pytest.raises(StoreError, match="at least 3"):
        write(store, topics=("atlas-deployment", "network-ports", "network-ports"))
    with pytest.raises(StoreError, match="unknown topic.*'networking'.*did you mean network-ports"):
        write(store, topics=("atlas-deployment", "networking", "kubernetes-cluster"))


def test_write_stamps_times_and_records_revision(store):
    seed_topics(store)
    m = write(store, expires_at="30d")
    assert m["id"] == 1
    assert m["created_at"] == fmt(NOW)
    assert m["expires_at"] == fmt(NOW + timedelta(days=30))
    assert m["status"] == "active"
    assert m["revision"] == 1
    assert m["topics"] == ["atlas-deployment", "kubernetes-cluster", "network-ports"]
    assert store.history("", 1)[0]["change_kind"] == "create"


def test_write_rejects_bad_confidence_and_relation(store):
    seed_topics(store)
    with pytest.raises(StoreError, match="confidence"):
        write(store, confidence="guess")
    write(store)
    with pytest.raises(StoreError, match="relation"):
        write(store, links=[(1, "loves")])


def test_edit_exact_string(store):
    seed_topics(store)
    write(store, body="alpha beta alpha")
    with pytest.raises(StoreError, match="appears 2 times"):
        store.edit_memory("", 1, old="alpha", new="gamma", now=NOW)
    m = store.edit_memory("", 1, old="alpha", new="gamma", replace_all=True, now=NOW + timedelta(minutes=1))
    assert m["body"] == "gamma beta gamma"
    assert m["revision"] == 2
    with pytest.raises(StoreError, match="not found"):
        store.edit_memory("", 1, old="zzz", new="y")
    with pytest.raises(StoreError, match="nothing to change"):
        store.edit_memory("", 1)


def test_edit_summary_expiry_topics(store):
    seed_topics(store)
    write(store)
    m = store.edit_memory("", 1, summary="Traefik owns 8080 on every interface.", expires_at="1y",
                          add_topics=["user-preferences"], remove_topics=["network-ports"], note="clarified", now=NOW)
    assert m["summary"] == "Traefik owns 8080 on every interface."
    assert m["expires_at"] == fmt(NOW + timedelta(days=365))
    assert m["topics"] == ["atlas-deployment", "kubernetes-cluster", "user-preferences"]
    with pytest.raises(StoreError, match="at least 3"):
        store.edit_memory("", 1, remove_topics=["user-preferences"])
    hist = store.history("", 1)
    assert hist[-1]["change_kind"] == "edit:summary+expires_at+topics"
    assert hist[-1]["note"] == "clarified"


def test_append_keeps_durable_memories_durable(store):
    seed_topics(store)
    write(store)
    m = store.append_memory("", 1, "more", extend_expiry_to="2d", now=NOW)
    assert m["expires_at"] is None


def test_append_only_extends_expiry(store):
    seed_topics(store)
    write(store, expires_at="10d")
    m = store.append_memory("", 1, "more detail", extend_expiry_to="2d", now=NOW)
    assert m["expires_at"] == fmt(NOW + timedelta(days=10))  # shorter request ignored
    assert m["body"].endswith("\n\nmore detail")
    m = store.append_memory("", 1, "even more", extend_expiry_to="never", now=NOW)
    assert m["expires_at"] is None
    with pytest.raises(StoreError, match="must not be empty"):
        store.append_memory("", 1, "   ")


def test_invalidate_freezes_and_links_successor(store):
    seed_topics(store)
    write(store)
    write(store, summary="Traefik was moved off 8080 on the host.")
    with pytest.raises(StoreError, match="at least 10"):
        store.invalidate_memory("", 1, "old")
    with pytest.raises(StoreError, match="supersede itself"):
        store.invalidate_memory("", 1, "superseded by itself?", superseded_by=1)
    m = store.invalidate_memory("", 1, "Traefik config changed on 2026-09-19.", superseded_by=2, now=NOW)
    assert m["status"] == "superseded"
    assert m["superseded_by"] == 2
    assert {(link["direction"], link["relation"], link["id"]) for link in m["links"]} == {("in", "supersedes", 2)}
    with pytest.raises(StoreError, match="frozen"):
        store.edit_memory("", 1, old="a", new="b")
    with pytest.raises(StoreError, match="frozen"):
        store.append_memory("", 1, "x")
    with pytest.raises(StoreError, match="already invalidated"):
        store.invalidate_memory("", 1, "again and again")
    with pytest.raises(StoreError, match="itself invalidated"):
        store.invalidate_memory("", 2, "cannot point at a dead one", superseded_by=1)


def test_read_missing(store):
    with pytest.raises(StoreError, match="does not exist"):
        store.read_memory("", 42)


# --- search ----------------------------------------------------------------


def test_search_ranks_summary_and_topics(store):
    seed_topics(store)
    write(store, summary="Traefik hijacks host port 8080 including loopback.")
    write(store, summary="The operator prefers short reports with a recap.", topics=("user-preferences", "atlas-deployment", "network-ports"),
          body="traefik traefik traefik")  # body-only match must not surface in summary scope
    out = store.search_memories("", "traefik", now=NOW)
    assert [r["id"] for r in out["results"]] == [1]
    out = store.search_memories("", "traefik", scope="full", now=NOW)
    assert {r["id"] for r in out["results"]} == {1, 2}
    out = store.search_memories("", "kubernetes", now=NOW)  # topic-name match
    assert [r["id"] for r in out["results"]] == [1]
    out = store.search_memories("", "what does the operator prefer for reports?", now=NOW)
    assert [r["id"] for r in out["results"]] == [2]


def test_search_is_time_aware(store):
    seed_topics(store)
    write(store, expires_at="5d")
    write(store, summary="ATLAS listens on 8090 as a user service.", now=NOW + timedelta(days=3))
    store.invalidate_memory("", 2, "port moved to 8091 in October", now=NOW + timedelta(days=10))
    ids = lambda out: [r["id"] for r in out["results"]]  # noqa: E731
    assert ids(store.search_memories("", now=NOW + timedelta(days=1))) == [1]
    assert ids(store.search_memories("", now=NOW + timedelta(days=4))) == [2, 1]
    assert ids(store.search_memories("", now=NOW + timedelta(days=6))) == [2]
    assert ids(store.search_memories("", now=NOW + timedelta(days=11))) == []
    assert ids(store.search_memories("", include_expired=True, include_invalidated=True, now=NOW + timedelta(days=11))) == [2, 1]
    # as_of rewinds: on day 4 both were valid
    out = store.search_memories("", as_of=fmt(NOW + timedelta(days=4)), now=NOW + timedelta(days=11))
    assert ids(out) == [2, 1]
    assert out["results"][1]["status"] == "active"
    assert store.search_memories("", include_expired=True, now=NOW + timedelta(days=6))["results"][1]["status"] == "expired"


def test_status_respects_as_of_for_later_invalidation(store):
    seed_topics(store)
    write(store)
    store.invalidate_memory("", 1, "wrong after the migration", now=NOW + timedelta(days=10))
    before = store.read_memory("", 1, as_of=fmt(NOW + timedelta(days=4)), now=NOW + timedelta(days=11))
    assert before["status"] == "active" and "invalidated_at" not in before
    after = store.read_memory("", 1, now=NOW + timedelta(days=11))
    assert after["status"] == "invalidated"
    with pytest.raises(StoreError, match="did not exist yet"):
        store.read_memory("", 1, as_of=fmt(NOW - timedelta(days=1)))


def test_time_travel_reconstructs_revisions(store):
    seed_topics(store)
    write(store, summary="Alpha was the name of the service.", body="v1", expires_at="30d")
    store.edit_memory("", 1, summary="Beta is the name of the service.", old="v1", new="v2", expires_at="1d", now=NOW + timedelta(days=5))
    hist = store.read_memory("", 1, as_of=fmt(NOW + timedelta(days=2)), now=NOW + timedelta(days=6))
    assert hist["summary"] == "Alpha was the name of the service."
    assert hist["body"] == "v1"
    assert hist["expires_at"] == fmt(NOW + timedelta(days=30))
    assert hist["revision"] == 1 and hist["status"] == "active"
    # search briefs use the same snapshot; at day 2 the memory was active with the old summary
    out = store.search_memories("", as_of=fmt(NOW + timedelta(days=2)), now=NOW + timedelta(days=6))
    assert [r["summary"] for r in out["results"]] == ["Alpha was the name of the service."]
    # and now it is expired (1d after day 5 = day 6)
    assert store.search_memories("", now=NOW + timedelta(days=6, hours=1))["results"] == []


def test_as_of_uses_the_expiry_in_force_then(store):
    seed_topics(store)
    write(store, expires_at="30d")
    store.edit_memory("", 1, expires_at="1d", now=NOW + timedelta(days=5))  # shortened later
    assert [r["id"] for r in store.search_memories("", as_of=fmt(NOW + timedelta(days=2)), now=NOW + timedelta(days=10))["results"]] == [1]
    assert store.search_memories("", now=NOW + timedelta(days=10))["results"] == []


def test_as_of_paginates_after_lifecycle_filter(store):
    seed_topics(store)
    for i in range(12):  # 12 memories that were expired at day 2 but were extended on day 5
        write(store, summary=f"Short-lived fact number {i} in the set.", expires_at="1d")
    write(store, summary="The one fact that was valid on day two.")
    for i in range(1, 13):
        store.edit_memory("", i, expires_at="1y", now=NOW + timedelta(days=5))
    out = store.search_memories("", as_of=fmt(NOW + timedelta(days=2)), limit=2, now=NOW + timedelta(days=6))
    assert [r["id"] for r in out["results"]] == [13]
    assert out["truncated"] is False


def test_expand_respects_lifecycle_filters(store):
    seed_topics(store)
    write(store)
    write(store, summary="An expired neighbour should stay hidden.", expires_at="1d")
    write(store, summary="A future neighbour should stay hidden too.", now=NOW + timedelta(days=5))
    store.link_memories("", 1, 2, "related", now=NOW)
    store.link_memories("", 1, 3, "related", now=NOW + timedelta(days=5))
    out = store.search_memories("", as_of=fmt(NOW + timedelta(days=2)), expand=True, now=NOW + timedelta(days=6))
    assert [r["id"] for r in out["results"]] == [1]
    out = store.search_memories("", as_of=fmt(NOW + timedelta(days=2)), expand=True, include_expired=True, now=NOW + timedelta(days=6))
    assert [r["id"] for r in out["results"]] == [1, 2]  # m2 expired at day 2 now shown; m3 not yet created at day 2


def test_search_filters_topics_and_expands_links(store):
    seed_topics(store)
    write(store)
    write(store, summary="The operator prefers short reports with a recap.", topics=("user-preferences", "atlas-deployment", "network-ports"))
    store.link_memories("", 2, 1, "related", now=NOW)
    out = store.search_memories("", topics=["user-preferences"], now=NOW)
    assert [r["id"] for r in out["results"]] == [2]
    out = store.search_memories("", topics=["user-preferences"], expand=True, now=NOW)
    assert [r["id"] for r in out["results"]] == [2, 1]
    assert out["results"][1]["via"] == {"id": 2, "relation": "related", "direction": "out"}


def test_search_truncation_and_limit(store):
    seed_topics(store)
    for i in range(5):
        write(store, summary=f"Fact number {i} about the deployment is recorded here.")
    out = store.search_memories("", limit=2, now=NOW)
    assert len(out["results"]) == 2 and out["truncated"] is True


def test_expiring(store):
    seed_topics(store)
    write(store, expires_at="2d")
    write(store, summary="ATLAS listens on 8090 as a user service.", expires_at="30d")
    write(store, summary="Durable fact with no expiry at all here.")
    assert [m["id"] for m in store.expiring("", "7d", now=NOW)] == [1]
    assert [m["id"] for m in store.expiring("", "2m", now=NOW)] == [1, 2]
    # already-expired memories are not "expiring"
    assert [m["id"] for m in store.expiring("", "2m", now=NOW + timedelta(days=3))] == [2]


# --- graph -----------------------------------------------------------------


def test_topic_graph(store):
    seed_topics(store)
    write(store)
    write(store, summary="ATLAS listens on 8090 as a user service.", topics=("atlas-deployment", "network-ports", "user-preferences"))
    g = store.graph("", now=NOW)
    names = {n["label"]: n for n in g["nodes"]}
    assert names["network-ports"]["memory_count"] == 2
    weights = {(e["from"], e["to"]): e["weight"] for e in g["edges"]}
    assert weights[("topic:atlas-deployment", "topic:network-ports")] == 2
    assert weights[("topic:atlas-deployment", "topic:kubernetes-cluster")] == 1
    assert g["mermaid"].startswith("graph LR")
    assert "co-occurs x2" in g["mermaid"]


def test_topic_neighbourhood_and_memory_bfs(store):
    seed_topics(store)
    write(store)
    write(store, summary="ATLAS listens on 8090 as a user service.", topics=("atlas-deployment", "network-ports", "user-preferences"))
    write(store, summary="Redeploy waits for 8090 to be released first.", topics=("atlas-deployment", "network-ports", "user-preferences"))
    store.link_memories("", 3, 2, "elaborates", now=NOW)
    store.link_memories("", 2, 1, "related", now=NOW)
    g = store.graph("", topic="user-preferences", now=NOW)
    kinds = {n["id"]: n["kind"] for n in g["nodes"]}
    assert kinds["m2"] == "memory" and kinds["m3"] == "memory" and "m1" in kinds  # m1 pulled in by the link
    assert {"from": "m3", "to": "m2", "relation": "elaborates"} in g["edges"]
    g1 = store.graph("", memory_id=3, depth=1, now=NOW)
    assert {n["id"] for n in g1["nodes"] if n["kind"] == "memory"} == {"m3", "m2"}
    g2 = store.graph("", memory_id=3, depth=2, now=NOW)
    assert {n["id"] for n in g2["nodes"] if n["kind"] == "memory"} == {"m3", "m2", "m1"}
    with pytest.raises(StoreError, match="not both"):
        store.graph("", topic="x", memory_id=1)
    with pytest.raises(StoreError, match="does not exist"):
        store.graph("", topic="nope")


def test_graph_links_respect_include_inactive(store):
    seed_topics(store)
    write(store)
    write(store, summary="An expired neighbour should stay hidden.", expires_at="1d")
    store.link_memories("", 1, 2, "related", now=NOW)
    later = NOW + timedelta(days=2)
    g = store.graph("", topic="network-ports", now=later)
    assert {n["id"] for n in g["nodes"] if n["kind"] == "memory"} == {"m1"}
    assert not [e for e in g["edges"] if e["relation"] == "related"]
    g = store.graph("", memory_id=1, depth=1, now=later)
    assert {n["id"] for n in g["nodes"] if n["kind"] == "memory"} == {"m1"}
    g = store.graph("", memory_id=1, depth=1, include_inactive=True, now=later)
    assert {n["id"] for n in g["nodes"] if n["kind"] == "memory"} == {"m1", "m2"}


def test_link_is_idempotent(store):
    seed_topics(store)
    write(store)
    write(store, summary="Second memory to link against here.")
    assert store.link_memories("", 2, 1, "supports", now=NOW)["created"] is True
    assert store.link_memories("", 2, 1, "supports", now=NOW + timedelta(days=1))["created"] is False
    assert store.read_memory("", 2)["revision"] == 2
    assert [h["change_kind"] for h in store.history("", 2)] == ["create", "link"]


def test_links_respect_as_of(store):
    seed_topics(store)
    write(store)
    write(store, summary="Second memory to link against here.")
    store.link_memories("", 2, 1, "supports", now=NOW + timedelta(days=5))
    early = store.read_memory("", 1, as_of=fmt(NOW + timedelta(days=1)), now=NOW + timedelta(days=6))
    assert early["links"] == []
    assert store.read_memory("", 1, now=NOW + timedelta(days=6))["links"][0]["id"] == 2
    out = store.search_memories("", as_of=fmt(NOW + timedelta(days=1)), expand=True, now=NOW + timedelta(days=6))
    assert all("via" not in r for r in out["results"])
    assert {r["link_count"] for r in out["results"]} == {0}


def test_near_duplicate_must_be_named_as_whole_slug(store):
    seed_topics(store)
    with pytest.raises(StoreError, match="looks close"):
        store.create_topic("", "network-port-map", "Which port belongs to which service.", "Unlike network-ports-legacy this is the live map.", NOW)


def test_link_records_revision(store):
    seed_topics(store)
    write(store)
    write(store, summary="Second memory to link against here.")
    store.link_memories("", 2, 1, "supports", now=NOW)
    hist = store.history("", 2)
    assert hist[-1]["change_kind"] == "link" and hist[-1]["note"] == "supports -> 1"
    assert store.read_memory("", 2)["revision"] == 2


def test_graph_hides_inactive_by_default(store):
    seed_topics(store)
    write(store, expires_at="1d")
    g = store.graph("", topic="network-ports", now=NOW + timedelta(days=2))
    assert not [n for n in g["nodes"] if n["kind"] == "memory"]
    g = store.graph("", topic="network-ports", include_inactive=True, now=NOW + timedelta(days=2))
    assert [n["status"] for n in g["nodes"] if n["kind"] == "memory"] == ["expired"]
    assert "[expired]" in g["mermaid"]


# --- durability ------------------------------------------------------------


def test_data_survives_reopen(tmp_path):
    s = Store(tmp_path / "m.db")
    seed_topics(s)
    write(s)
    s.close()
    s2 = Store(tmp_path / "m.db")
    assert s2.read_memory("", 1)["summary"].startswith("Traefik")
    assert len(s2.list_topics("")) == 4
    assert [r["id"] for r in s2.search_memories("", "traefik")["results"]] == [1]
    s2.close()


def test_failed_write_rolls_back(store):
    seed_topics(store)
    with pytest.raises(StoreError):
        write(store, links=[(99, "related")])  # target does not exist -> whole insert rolls back
    assert store.search_memories("", include_expired=True, include_invalidated=True)["results"] == []


def test_tenant_key_is_not_lossy():
    from strict_memory_mcp.store import sanitize_tenant

    assert sanitize_tenant(" A.B@Example.com ", True) == "a.b@example.com"
    assert sanitize_tenant("a_b@example.com", True) != sanitize_tenant("a.b@example.com", True)
    assert sanitize_tenant("anything", False) == ""


def test_store_is_thread_safe(tmp_path):
    import threading

    s = Store(tmp_path / "t.db")
    seed_topics(s)
    errors = []

    def worker(i):
        try:
            for j in range(10):
                s.write_memory("", f"Thread {i} wrote memory number {j} safely.", "b", ("atlas-deployment", "network-ports", "kubernetes-cluster"))
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(s.search_memories("", limit=200)["results"]) == 40
    s.close()


def test_tenants_are_isolated(store):
    seed_topics(store, tenant="a")
    store.write_memory("a", "Tenant A knows this fact and no one else.", "b", ("atlas-deployment", "network-ports", "kubernetes-cluster"), now=NOW)
    assert store.list_topics("b") == []
    with pytest.raises(StoreError, match="does not exist"):
        store.read_memory("b", 1)
    assert store.search_memories("b", "tenant")["results"] == []
