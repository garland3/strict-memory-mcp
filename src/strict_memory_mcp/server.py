"""FastMCP tool surface over :mod:`strict_memory_mcp.store`."""

from __future__ import annotations

import functools
import inspect
import json
from typing import Annotated

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

from . import store as storemod
from .config import ServerConfig, get_config, is_configured
from .embeddings import embedder_from_env
from .seed import ensure_seeded
from .store import Store, StoreError

_INSTRUCTIONS = (
    "Strict durable memory. One memory = one fact: a one-sentence summary stating the claim (what search "
    "ranks) plus a Markdown body holding evidence, context, caveats, and where the fact came from. Every "
    "memory cites at least two topics from a strict list, is stamped by the server, may carry an expiry, and "
    "is never deleted: invalidate_memory retires it with a reason (optionally naming a successor) and every "
    "change keeps a revision. A starter topic set is seeded automatically on first use. "
    "When to write: the user states a preference, a decision plus its reason, a stable fact about their "
    "environment, a person or relationship, a recurring workflow, or a lesson learned after a failure. Do "
    "not write: transient task state, anything derivable from files in the repo, secrets or credentials, or "
    "duplicates — search before you write. "
    "Expiry: durable facts (preferences, people, architecture) get none. Drifting environment state (ports, "
    "versions, URLs, 'currently working on') gets 30d to 90d. Schedules and reminders get the date they are "
    "about. When unsure, prefer an expiry: expiring_memories lists lapsing facts so they can be renewed. "
    "Choose the change deliberately: edit_memory when the fact is the same but details changed; "
    "append_memory when you learned more about the same fact (it can only extend expiry); when the fact "
    "itself changed, write_memory a new one, then invalidate the old with superseded_by pointing at it; "
    "invalidate with a reason when a memory was simply wrong. "
    "Topics: reuse them. Call suggest_topics(text) on what you are about to write, then list_topics. "
    "create_topic only when nothing fits, with a justification that names the near-duplicates and says what "
    "would belong here but not there; names are general nouns (what it is about), never adjectives or "
    "one-off task names. If topics drift, merge_topics(source, target, reason) repairs them. "
    "Search: 1-3 distinctive words beat a full sentence; narrow with topics; as_of answers 'what did we "
    "believe on <date>'; expand=true shows each hit's neighbourhood; scope='full' only when summaries did "
    "not hit. Search is hybrid keyword + semantic when embeddings are configured. "
    "Also: edit_memory does exact-string body replacement plus summary/expiry/topic changes; link_memories "
    "records supersedes/supports/contradicts/elaborates/depends-on/related edges; memory_graph gives a topic "
    "map or a link neighbourhood as JSON + Mermaid."
)

_MT_NOTE = (
    "Multi-tenant mode is on: topics and memories are namespaced per authenticated user via the injected "
    "_atlas_user; the catalog cannot be primed here, so call list_topics."
)

mcp = FastMCP("strict-memory-mcp", instructions=_INSTRUCTIONS)

_store: Store | None = None


def get_store() -> Store:
    global _store
    cfg = get_config()
    if _store is None or _store.db_path != cfg.db_path:
        if _store is not None:
            _store.close()
        _store = Store(cfg.db_path, embedder=embedder_from_env(cfg))
    return _store


def reset_store() -> None:
    """Close and forget the cached store (tests swap db paths)."""
    global _store
    if _store is not None:
        _store.close()
    _store = None


def _tenant(atlas_user: str | None) -> str:
    try:
        tenant = storemod.sanitize_tenant(atlas_user, get_config().multi_tenant)
    except StoreError as exc:
        raise ToolError(str(exc)) from exc
    # Cold start: a fresh tenant has no topics, which would make the first
    # write_memory fail; seed the starter catalog once. A seeding problem must
    # never break the tool call, so it is swallowed here.
    try:
        ensure_seeded(get_store(), tenant)
    except StoreError:
        pass
    return tenant


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)


def _guard(fn):
    """Translate StoreError into ToolError so the model sees the policy message."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except StoreError as exc:
            raise ToolError(str(exc)) from exc

    return wrapper


_AtlasUser = Annotated[str | None, Field(description="injected by the Atlas backend; do not supply")]

_TopicList = Annotated[
    list[str] | None,
    Field(description=f"Topic names; at least {storemod.MIN_TOPICS_PER_MEMORY} distinct existing topics"),
]


# ---------------------------------------------------------------------------
# Topics


@_guard
def list_topics(
    query: Annotated[str | None, Field(description="Optional substring filter on name or description")] = None,
    _atlas_user: _AtlasUser = None,
) -> str:
    """List the strict topic list with memory counts. Call this before writing or changing anything.

    Returns [{name, description, created_at, memory_count, active_count}]. Every memory cites at least two
    of these names; reuse them. If none fit what you are about to write, try suggest_topics(text) first,
    then create_topic.
    """
    return _dump(get_store().list_topics(_tenant(_atlas_user), query))


@_guard
def create_topic(
    name: Annotated[str, Field(description="Slug: lowercase letters, digits, single hyphens, e.g. 'atlas-deployment'")],
    description: Annotated[str, Field(description="What belongs in this topic (10-300 chars); written for future retrieval")],
    justification: Annotated[
        str,
        Field(
            description="Why no existing topic covers this. If the server reports near-duplicates, name each one "
            "and say what belongs here but not there."
        ),
    ],
    _atlas_user: _AtlasUser = None,
) -> str:
    """Add a topic. Topics are cheap to reuse and costly to fragment, so the server refuses near-duplicate
    names and descriptions unless the justification names each of them and says what would belong here but
    not there.

    Names are general nouns for what memories in it are about (e.g. 'atlas-deployment'), never adjectives
    or one-off task names. Check suggest_topics(text) first.
    """
    return _dump(get_store().create_topic(_tenant(_atlas_user), name, description, justification))


@_guard
def suggest_topics(
    text: Annotated[str, Field(description="The summary and/or description you are about to file")],
    limit: Annotated[int, Field(ge=1, le=20, description="Max suggestions to return")] = 5,
    _atlas_user: _AtlasUser = None,
) -> str:
    """Find existing topics that could cover a proposed memory. Call before create_topic.

    Scores each topic by shared words with its name and description, and by how many active memories that
    match the text already sit in it. Returns [{name, description, score, why, active_count}], best first.
    """
    return _dump(get_store().suggest_topics(_tenant(_atlas_user), text, limit))


@_guard
def merge_topics(
    source: Annotated[str, Field(description="Topic to fold away")],
    target: Annotated[str, Field(description="Topic that absorbs the source's memories")],
    reason: Annotated[str, Field(description="Why both are one concern (at least 10 chars); kept in every revision note")],
    _atlas_user: _AtlasUser = None,
) -> str:
    """Repair topic drift by merging source into target: every memory of source gains target (memories
    already there are left alone), each move is recorded as a revision, and the source topic is hidden
    from the topic list and graph while writes naming it are redirected to the target. Nothing is deleted.
    """
    return _dump(get_store().merge_topics(_tenant(_atlas_user), source, target, reason))


# ---------------------------------------------------------------------------
# Memories


@_guard
def write_memory(
    summary: Annotated[str, Field(description="Exactly one sentence (15-240 chars) stating the fact; this is what search ranks")],
    body: Annotated[str, Field(description="Markdown detail: context, evidence, caveats. Up to 64 KB")],
    topics: _TopicList,
    expires_at: Annotated[
        str | None,
        Field(description="Optional expiry: ISO-8601 or relative (12h, 7d, 2w, 6m, 1y). Omit or 'never' for durable facts"),
    ] = None,
    confidence: Annotated[str, Field(description="observed (seen directly), stated (told by the user), or inferred")] = "stated",
    links: Annotated[
        list[str] | None,
        Field(description="Optional typed links as 'relation:id', e.g. ['elaborates:12', 'contradicts:7']"),
    ] = None,
    _atlas_user: _AtlasUser = None,
) -> str:
    """Create a memory: one fact per memory. The summary is the claim (one sentence; search ranks it); the
    body holds evidence, context, caveats, and where the fact came from; at least two existing topics are
    required.

    Write a memory when the user states a preference, a decision plus its reason, a stable fact about
    their environment, a person or relationship, a recurring workflow, or a lesson learned after a
    failure — and search first to avoid duplicates. Expiry: none for durable facts (preferences, people,
    architecture); 30d-90d for drifting environment state (ports, versions, URLs, 'currently working on');
    the date for schedules and reminders; when unsure, an expiry is safer than none. Creation time is
    stamped by the server. Returns the stored memory including its new id.
    """
    parsed = []
    for item in links or []:
        rel, _, ident = item.partition(":")
        if not ident.strip().isdigit():
            raise ToolError(f"link {item!r} must look like 'relation:id'")
        parsed.append((int(ident), rel.strip()))
    return _dump(
        get_store().write_memory(
            _tenant(_atlas_user), summary, body, topics or [], expires_at=expires_at, confidence=confidence, links=parsed
        )
    )


@_guard
def read_memory(
    memory_id: Annotated[int, Field(description="Memory id from search_memories or write_memory")],
    include_history: Annotated[bool, Field(description="Also return the revision log (summary and expiry per revision)")] = False,
    as_of: Annotated[str | None, Field(description="Read the memory as it stood at this ISO-8601 time; default now")] = None,
    _atlas_user: _AtlasUser = None,
) -> str:
    """Read one memory in full: summary, topics, body, timestamps, status, links, and optionally its history.
    Expired and invalidated memories stay readable by id. With as_of, summary/body/expiry/status are
    reconstructed from the revision log as of that moment.
    """
    return _dump(get_store().read_memory(_tenant(_atlas_user), memory_id, include_history=include_history, as_of=as_of))


@_guard
def search_memories(
    query: Annotated[
        str | None,
        Field(description="Free text; matched against summary and topic names (prefix, OR, bm25-ranked). Omit to list by recency"),
    ] = None,
    topics: Annotated[list[str] | None, Field(description="Only memories in any of these topics")] = None,
    as_of: Annotated[str | None, Field(description="Return what was valid at this ISO-8601 time; default now")] = None,
    include_expired: Annotated[bool, Field(description="Also return memories whose expiry has passed")] = False,
    include_invalidated: Annotated[bool, Field(description="Also return invalidated/superseded memories")] = False,
    scope: Annotated[str, Field(description="'summary' (default: summary + topics) or 'full' (also body)")] = "summary",
    expand: Annotated[bool, Field(description="Add one hop of linked memories for the top hits, marked 'via'")] = False,
    limit: Annotated[int, Field(ge=1, le=200)] = 20,
    _atlas_user: _AtlasUser = None,
) -> str:
    """Find memories. Ranks one-sentence summaries and topic names (hybrid keyword + semantic when embeddings
    are configured), filtered to what was valid as of a moment (default now), so stale and retired facts
    stay out of the way unless asked for.

    Query with 1-3 distinctive words, not a full sentence. Narrow with topics. as_of asks 'what did we
    believe on <date>'. expand=true adds one hop of linked neighbours for the top hits; scope='full' only
    when summary-scoped search did not hit. Read a hit with read_memory.
    """
    return _dump(
        get_store().search_memories(
            _tenant(_atlas_user),
            query,
            topics or [],
            as_of=as_of,
            include_expired=include_expired,
            include_invalidated=include_invalidated,
            scope=scope,
            expand=expand,
            limit=limit,
        )
    )


@_guard
def edit_memory(
    memory_id: Annotated[int, Field(description="Memory to change")],
    old: Annotated[str | None, Field(description="Exact body text to replace (must match character-for-character)")] = None,
    new: Annotated[str | None, Field(description="Replacement text")] = None,
    replace_all: Annotated[bool, Field(description="Replace every occurrence; default requires exactly one")] = False,
    summary: Annotated[str | None, Field(description="New one-sentence summary")] = None,
    expires_at: Annotated[str | None, Field(description="New expiry (ISO/relative) or 'never'")] = None,
    add_topics: Annotated[list[str] | None, Field(description="Topics to add")] = None,
    remove_topics: Annotated[list[str] | None, Field(description="Topics to remove (at least 2 must remain)")] = None,
    note: Annotated[str | None, Field(description="Why this edit was made; stored in the revision log")] = None,
    _atlas_user: _AtlasUser = None,
) -> str:
    """Change a memory in place: exact-string body replacement (like a code editor's edit), and/or a new
    summary, expiry, or topic set. Use this when the fact is the same but details changed. When the fact
    itself changed, write a new memory and invalidate the old one with superseded_by instead. Records a
    revision; invalidated memories are frozen.
    """
    return _dump(
        get_store().edit_memory(
            _tenant(_atlas_user),
            memory_id,
            old=old,
            new=new,
            replace_all=replace_all,
            summary=summary,
            expires_at=expires_at,
            add_topics=add_topics or [],
            remove_topics=remove_topics or [],
            note=note,
        )
    )


@_guard
def append_memory(
    memory_id: Annotated[int, Field(description="Memory to extend")],
    text: Annotated[str, Field(description="Markdown to add at the end of the body")],
    extend_expiry_to: Annotated[str | None, Field(description="Optional later expiry; an earlier date is ignored")] = None,
    _atlas_user: _AtlasUser = None,
) -> str:
    """Add text to a memory's body: use this when you learned more about the same fact, not when the fact
    itself changed. Can only lengthen the memory's life, never shorten it.
    """
    return _dump(get_store().append_memory(_tenant(_atlas_user), memory_id, text, extend_expiry_to=extend_expiry_to))


@_guard
def invalidate_memory(
    memory_id: Annotated[int, Field(description="Memory to retire")],
    reason: Annotated[str, Field(description="Why it no longer holds (at least 10 chars); kept forever")],
    superseded_by: Annotated[int | None, Field(description="Id of the memory that replaces it, if any")] = None,
    _atlas_user: _AtlasUser = None,
) -> str:
    """Retire a memory. Use when the fact itself changed (after writing its successor, passed as superseded_by)
    or when it was simply wrong (give the reason). Nothing is deleted: it drops out of default search,
    keeps its history, and points at its successor (a 'supersedes' link is recorded from the successor).
    """
    return _dump(get_store().invalidate_memory(_tenant(_atlas_user), memory_id, reason, superseded_by=superseded_by))


@_guard
def link_memories(
    from_id: Annotated[int, Field(description="Source memory id")],
    to_id: Annotated[int, Field(description="Target memory id")],
    relation: Annotated[str, Field(description="One of: " + ", ".join(storemod.RELATIONS))],
    _atlas_user: _AtlasUser = None,
) -> str:
    """Record a typed edge between two memories (from -> to). Idempotent. Relations: supersedes (newer fact
    replaces an older one), supports, contradicts, elaborates, depends-on, related.
    """
    return _dump(get_store().link_memories(_tenant(_atlas_user), from_id, to_id, relation))


@_guard
def expiring_memories(
    within: Annotated[str, Field(description="Horizon as a relative span, e.g. 7d, 24h, 2w")] = "7d",
    _atlas_user: _AtlasUser = None,
) -> str:
    """List active memories whose expiry falls within the horizon, soonest first, so they can be renewed
    (append_memory with extend_expiry_to) or retired (invalidate_memory) deliberately.
    """
    return _dump(get_store().expiring(_tenant(_atlas_user), within))


@_guard
def memory_graph(
    topic: Annotated[str | None, Field(description="Show this topic's memories, their links and sibling topics")] = None,
    memory_id: Annotated[int | None, Field(description="Show the link neighbourhood around this memory")] = None,
    depth: Annotated[int, Field(description="Hops to follow from memory_id", ge=0, le=4)] = 1,
    include_inactive: Annotated[bool, Field(description="Include expired and invalidated memories")] = False,
    _atlas_user: _AtlasUser = None,
) -> str:
    """Return a graph view as {nodes, edges, mermaid}. With no arguments: the topic map (topics as nodes,
    edges weighted by how many memories share both). With topic: that topic's neighbourhood. With
    memory_id: BFS over typed links. The mermaid string can be shown to the user as-is.
    """
    return _dump(
        get_store().graph(_tenant(_atlas_user), topic=topic, memory_id=memory_id, depth=depth, include_inactive=include_inactive)
    )


# ---------------------------------------------------------------------------
# Registration

_READ_TOOLS = {
    "list_topics": list_topics,
    "suggest_topics": suggest_topics,
    "read_memory": read_memory,
    "search_memories": search_memories,
    "expiring_memories": expiring_memories,
    "memory_graph": memory_graph,
}
_WRITE_TOOLS = {
    "create_topic": create_topic,
    "merge_topics": merge_topics,
    "write_memory": write_memory,
    "edit_memory": edit_memory,
    "append_memory": append_memory,
    "invalidate_memory": invalidate_memory,
    "link_memories": link_memories,
}


def _without_tenant_param(fn):
    """Same callable, but the published signature omits ``_atlas_user``.

    Single-tenant clients must not see an ATLAS-only parameter; FastMCP builds the
    schema from ``inspect.signature``, which honours ``__signature__``.
    """
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values() if p.name != "_atlas_user"]

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        kwargs.pop("_atlas_user", None)
        return fn(*args, **kwargs)

    wrapper.__signature__ = sig.replace(parameters=params)  # type: ignore[attr-defined]
    hints = dict(getattr(fn, "__annotations__", {}))
    hints.pop("_atlas_user", None)
    wrapper.__annotations__ = hints
    return wrapper


def register_tools(cfg: ServerConfig | None = None) -> None:
    """(Re)register tools according to the config; idempotent."""
    cfg = cfg or get_config()
    for name in list(_READ_TOOLS) + list(_WRITE_TOOLS):
        try:
            mcp.local_provider.remove_tool(name)
        except Exception:
            pass
    if cfg.multi_tenant:
        mcp.instructions = _INSTRUCTIONS + "\n\n" + _MT_NOTE
        adapt = lambda fn: fn  # noqa: E731
    else:
        catalog = ""
        if is_configured():  # never create a database file merely by importing this module
            try:
                catalog = storemod.prime_catalog(get_store(), "")
            except Exception:
                catalog = ""
        mcp.instructions = _INSTRUCTIONS + "\n\n" + (f"Known topics:\n{catalog}" if catalog else "No topics yet.")
        adapt = _without_tenant_param
    for name, fn in _READ_TOOLS.items():
        mcp.tool(adapt(fn), name=name, annotations={"readOnlyHint": True})
    if not cfg.read_only:
        for name, fn in _WRITE_TOOLS.items():
            mcp.tool(adapt(fn), name=name, annotations={"destructiveHint": name in ("invalidate_memory", "merge_topics")})


register_tools()
