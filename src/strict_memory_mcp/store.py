"""SQLite-backed store for strict, topic-governed memories.

Design in one paragraph: every memory is a one-sentence *summary* plus a
Markdown *body*, belongs to at least two topics drawn from a strict,
model-curated topic list, carries a server-stamped creation time and an
optional expiry, and is never deleted. Retrieval ranks the summary and the
topic list first (FTS5 + bm25), is aware of time (what was valid *as of* a
moment), and can follow explicit typed links between memories. Every mutation
appends a revision row so history is auditable.

The module is deliberately free of MCP concerns: it takes a ``tenant`` string
and a ``now`` timestamp and raises ``StoreError`` with messages written for a
model to read and act on.
"""

from __future__ import annotations

import difflib
import functools
import hashlib
import re
import sqlite3
import threading
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .embeddings import Embedder, blob_vector, vector_blob

# ---------------------------------------------------------------------------
# Policy constants (the "strict" in strict memory). Kept together so the README
# can point at one place.

MIN_TOPICS_PER_MEMORY = 2
TOPIC_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
TOPIC_NAME_MIN, TOPIC_NAME_MAX = 3, 48
TOPIC_DESCRIPTION_MIN, TOPIC_DESCRIPTION_MAX = 10, 300
TOPIC_JUSTIFICATION_MIN = 20
NEAR_DUPLICATE_RATIO = 0.8  # difflib ratio on names above which a topic is "near" another
SUMMARY_MIN, SUMMARY_MAX = 15, 240
BODY_MAX = 64 * 1024
REASON_MIN = 10
RELATIONS = ("supersedes", "supports", "contradicts", "elaborates", "depends-on", "related")
CONFIDENCE = ("observed", "stated", "inferred")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "i", "in", "is", "it",
    "of", "on", "or", "that", "the", "this", "to", "was", "what", "when", "where", "which", "who",
    "with", "you", "your", "me", "my", "we", "our", "do", "does", "did", "about",
}

_ABBREVIATIONS = {"e.g", "eg", "i.e", "ie", "etc", "vs", "cf", "dr", "mr", "mrs", "ms", "st", "no", "approx", "min", "max"}

_RELATIVE_RE = re.compile(r"^(\d+)\s*([hdwmy])$", re.IGNORECASE)


class StoreError(ValueError):
    """Raised for any policy or lookup failure; the message is model-facing."""


# ---------------------------------------------------------------------------
# Time helpers


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def fmt(dt: datetime) -> str:
    """Canonical storage format: ``YYYY-MM-DDTHH:MM:SSZ`` (sorts lexically)."""
    return dt.astimezone(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_when(value: str, now: datetime) -> datetime:
    """Parse an absolute ISO-8601 stamp or a relative span like ``7d``, ``12h``, ``2w``, ``6m``, ``1y``."""
    text = value.strip()
    m = _RELATIVE_RE.match(text)
    if m:
        n, unit = int(m.group(1)), m.group(2).lower()
        delta = {
            "h": timedelta(hours=n),
            "d": timedelta(days=n),
            "w": timedelta(weeks=n),
            "m": timedelta(days=30 * n),
            "y": timedelta(days=365 * n),
        }[unit]
        return now + delta
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise StoreError(
            f"could not parse time {value!r}; use ISO-8601 (2026-12-31 or 2026-12-31T08:00:00Z) "
            "or a relative span like 12h, 7d, 2w, 6m, 1y"
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def parse_expiry(value: str | None, now: datetime) -> str | None:
    """Validate an optional expiry; ``None``/``never``/``durable`` mean no expiry."""
    if value is None:
        return None
    if value.strip().lower() in ("", "never", "none", "durable", "permanent"):
        return None
    dt = parse_when(value, now)
    if dt <= now:
        raise StoreError(f"expires_at {value!r} resolves to {fmt(dt)}, which is not in the future")
    return fmt(dt)


# ---------------------------------------------------------------------------
# Validation helpers


def validate_summary(summary: str) -> str:
    text = " ".join(summary.split())
    if len(text) < SUMMARY_MIN:
        raise StoreError(f"summary is too short ({len(text)} chars; minimum {SUMMARY_MIN}); state the fact in one full sentence")
    if len(text) > SUMMARY_MAX:
        raise StoreError(f"summary is too long ({len(text)} chars; maximum {SUMMARY_MAX}); keep it to one sentence and put detail in body")
    if text[-1] not in ".!?":
        raise StoreError("summary must be one complete sentence ending with a period")
    # A terminator followed by whitespace starts a second sentence, unless the
    # word before it is a known abbreviation or an initial ("e.g.", "v1.", "J.").
    for m in re.finditer(r"(\S+)[.!?]\s+\S", text[:-1]):
        word = m.group(1).lower().rstrip(".!?")
        if word in _ABBREVIATIONS or len(word) <= 1 or re.search(r"\d$", word):
            continue
        raise StoreError("summary must be exactly one sentence; move the rest into body")
    return text


def validate_body(body: str) -> str:
    text = body.strip("\n")
    if not text.strip():
        raise StoreError("body must not be empty; if the summary says it all, repeat it as the body")
    if len(text.encode("utf-8")) > BODY_MAX:
        raise StoreError(f"body exceeds {BODY_MAX // 1024} KB; split it into several memories linked with link_memories")
    return text


def validate_topic_name(name: str) -> str:
    slug = name.strip().lower()
    if not (TOPIC_NAME_MIN <= len(slug) <= TOPIC_NAME_MAX) or not TOPIC_NAME_RE.match(slug):
        raise StoreError(
            f"topic name {name!r} is invalid; use {TOPIC_NAME_MIN}-{TOPIC_NAME_MAX} lowercase letters, digits and single hyphens, "
            "e.g. 'atlas-deployment'"
        )
    return slug


def validate_reason(reason: str, what: str) -> str:
    text = " ".join(reason.split())
    if len(text) < REASON_MIN:
        raise StoreError(f"{what} must explain why in at least {REASON_MIN} characters")
    return text


def sanitize_tenant(user: str | None, multi_tenant: bool) -> str:
    """Map the injected ATLAS user to a tenant key. Single-tenant mode always yields ''."""
    if not multi_tenant:
        return ""
    if not user or not user.strip():
        raise StoreError("multi-tenant mode is on but no _atlas_user was injected; refusing to touch a shared namespace")
    # The identity is a database key, not a path, so it is kept verbatim apart
    # from case and surrounding whitespace: no lossy character mapping that
    # could fold two authenticated users into one tenant.
    return user.strip().lower()


def fts_query(query: str) -> str:
    """Turn free text into a forgiving FTS5 expression: prefix-matched tokens joined by OR.

    OR (not AND) so a whole sentence still ranks the best partial matches
    instead of matching nothing; bm25 then orders by how much matched.
    Quoted "exact phrase" segments are kept as phrases.
    """
    phrases = re.findall(r'"([^"]+)"', query)
    rest = re.sub(r'"[^"]+"', " ", query)
    tokens = [t for t in re.findall(r"[A-Za-z0-9_]+", rest.lower()) if t not in _STOPWORDS and len(t) > 1]
    parts = [f'"{p.strip()}"' for p in phrases if p.strip()]
    parts += [f'"{t}"*' for t in tokens]
    return " OR ".join(parts)


def _stem(token: str) -> str:
    """Crude suffix stripper so 'ports'/'porting'/'ported' meet 'port'; only words longer than 4 chars."""
    if len(token) > 4:
        for suffix in ("ing", "ed", "s"):
            if token.endswith(suffix):
                return token[: -len(suffix)]
    return token


# ---------------------------------------------------------------------------
# Schema

# The membership table is versioned: a row is open from added_at until
# removed_at (NULL = still a member), and re-adding a topic appends a new row.
_MEMORY_TOPICS_COLUMNS = """(
    memory_id INTEGER NOT NULL REFERENCES memories(id),
    topic_id  INTEGER NOT NULL REFERENCES topics(id),
    added_at  TEXT NOT NULL,
    removed_at TEXT,
    PRIMARY KEY (memory_id, topic_id, added_at)
)"""

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS topics (
    id            INTEGER PRIMARY KEY,
    tenant        TEXT NOT NULL DEFAULT '',
    name          TEXT NOT NULL,
    description   TEXT NOT NULL,
    justification TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    merged_into   INTEGER REFERENCES topics(id),
    merged_at     TEXT,
    UNIQUE (tenant, name)
);
CREATE TABLE IF NOT EXISTS memories (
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
CREATE INDEX IF NOT EXISTS memories_tenant_created ON memories (tenant, created_at);
CREATE TABLE IF NOT EXISTS memory_topics {_MEMORY_TOPICS_COLUMNS};
CREATE INDEX IF NOT EXISTS memory_topics_topic ON memory_topics (topic_id);
CREATE TABLE IF NOT EXISTS memory_links (
    from_id    INTEGER NOT NULL REFERENCES memories(id),
    to_id      INTEGER NOT NULL REFERENCES memories(id),
    relation   TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (from_id, to_id, relation)
);
CREATE INDEX IF NOT EXISTS memory_links_to ON memory_links (to_id);
CREATE TABLE IF NOT EXISTS memory_revisions (
    id          INTEGER PRIMARY KEY,
    memory_id   INTEGER NOT NULL REFERENCES memories(id),
    revision    INTEGER NOT NULL,
    change_kind TEXT NOT NULL,
    note        TEXT,
    summary     TEXT NOT NULL,
    body        TEXT NOT NULL,
    expires_at  TEXT,
    topics      TEXT,
    changed_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS memory_revisions_memory ON memory_revisions (memory_id, revision);
CREATE TABLE IF NOT EXISTS memory_embeddings (
    memory_id INTEGER PRIMARY KEY REFERENCES memories(id),
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    text_hash TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    summary, topics, body, tokenize = 'porter unicode61'
);
"""


def _synchronized(method):
    """Serialize public store methods: one connection, one operation at a time."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class Store:
    """One SQLite file; every public method is tenant-scoped, serialized and atomic."""

    def __init__(self, db_path: Path | str, embedder: Embedder | None = None):
        self.db_path = Path(db_path)
        self.embedder = embedder
        self._lock = threading.RLock()
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), isolation_level=None, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        if str(db_path) != ":memory:":
            self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA synchronous = FULL")
        self.conn.executescript(_SCHEMA)
        self._migrate()
        # Databases created before merge_topics existed lack the merge columns; add them idempotently
        # (fresh databases already have them from _SCHEMA, so the ALTER raises and is ignored).
        for stmt in (
            "ALTER TABLE topics ADD COLUMN merged_into INTEGER REFERENCES topics(id)",
            "ALTER TABLE topics ADD COLUMN merged_at TEXT",
        ):
            try:
                self.conn.execute(stmt)
            except sqlite3.OperationalError:
                pass

    def close(self) -> None:
        self.conn.close()
        close = getattr(self.embedder, "close", None)
        if close is not None:
            close()

    def _migrate(self) -> None:
        """Idempotent upgrades for databases created before membership was versioned."""
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(memory_topics)")}
        if "added_at" not in cols:
            self._begin()
            try:
                self.conn.execute(f"CREATE TABLE memory_topics_new {_MEMORY_TOPICS_COLUMNS}")
                self.conn.execute(
                    "INSERT INTO memory_topics_new (memory_id, topic_id, added_at, removed_at)"
                    " SELECT mt.memory_id, mt.topic_id, m.created_at, NULL"
                    " FROM memory_topics mt JOIN memories m ON m.id = mt.memory_id"
                )
                self.conn.execute("DROP TABLE memory_topics")
                self.conn.execute("ALTER TABLE memory_topics_new RENAME TO memory_topics")
                self.conn.execute("CREATE INDEX IF NOT EXISTS memory_topics_topic ON memory_topics (topic_id)")
                self._commit()
            except Exception:
                self._rollback()
                raise
        try:
            self.conn.execute("ALTER TABLE memory_revisions ADD COLUMN topics TEXT")
        except sqlite3.OperationalError:
            pass  # the column is already there

    # -- transactions -------------------------------------------------------

    def _begin(self) -> None:
        self.conn.execute("BEGIN IMMEDIATE")

    def _commit(self) -> None:
        self.conn.execute("COMMIT")

    def _rollback(self) -> None:
        try:
            self.conn.execute("ROLLBACK")
        except sqlite3.OperationalError:
            pass

    # -- topics -------------------------------------------------------------

    @_synchronized
    def list_topics(self, tenant: str, query: str | None = None, now: datetime | None = None) -> list[dict]:
        now = now or utcnow()
        rows = self.conn.execute(
            """
            SELECT t.id, t.name, t.description, t.justification, t.created_at,
                   COUNT(mt.memory_id) AS memory_count,
                   SUM(CASE WHEN m.id IS NOT NULL AND m.invalidated_at IS NULL
                                 AND (m.expires_at IS NULL OR m.expires_at > ?)
                            THEN 1 ELSE 0 END) AS active_count
            FROM topics t
            LEFT JOIN memory_topics mt ON mt.topic_id = t.id AND mt.removed_at IS NULL
            LEFT JOIN memories m ON m.id = mt.memory_id
            WHERE t.tenant = ? AND t.merged_into IS NULL
            GROUP BY t.id ORDER BY t.name
            """,
            (fmt(now), tenant),
        ).fetchall()
        out = []
        needle = (query or "").strip().lower()
        for r in rows:
            if needle and needle not in r["name"] and needle not in r["description"].lower():
                continue
            out.append(
                {
                    "name": r["name"],
                    "description": r["description"],
                    "created_at": r["created_at"],
                    "memory_count": r["memory_count"],
                    "active_count": r["active_count"] or 0,
                }
            )
        return out

    def _topic_rows(self, tenant: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT id, name, description FROM topics WHERE tenant = ? AND merged_into IS NULL", (tenant,)
        ).fetchall()

    @_synchronized
    def similar_topics(self, tenant: str, name: str, description: str = "") -> list[dict]:
        """Existing topics whose name is close to ``name`` (ratio >= NEAR_DUPLICATE_RATIO) or share a token."""
        name_tokens = set(name.split("-"))
        desc_tokens = {t for t in re.findall(r"[a-z0-9]+", description.lower()) if t not in _STOPWORDS}
        hits = []
        for r in self._topic_rows(tenant):
            ratio = difflib.SequenceMatcher(None, name, r["name"]).ratio()
            other_tokens = set(r["name"].split("-"))
            other_desc = {t for t in re.findall(r"[a-z0-9]+", r["description"].lower()) if t not in _STOPWORDS}
            shared_name = name_tokens & other_tokens
            desc_overlap = len(desc_tokens & other_desc) / max(1, len(desc_tokens | other_desc))
            if ratio >= NEAR_DUPLICATE_RATIO or shared_name or desc_overlap >= 0.5:
                hits.append(
                    {
                        "name": r["name"],
                        "description": r["description"],
                        "name_similarity": round(ratio, 2),
                        "shared_words": sorted(shared_name),
                        "description_overlap": round(desc_overlap, 2),
                    }
                )
        hits.sort(key=lambda h: (-h["name_similarity"], -h["description_overlap"], h["name"]))
        return hits

    @_synchronized
    def create_topic(
        self, tenant: str, name: str, description: str, justification: str, now: datetime | None = None
    ) -> dict:
        now = now or utcnow()
        slug = validate_topic_name(name)
        desc = " ".join(description.split())
        if not (TOPIC_DESCRIPTION_MIN <= len(desc) <= TOPIC_DESCRIPTION_MAX):
            raise StoreError(
                f"description must be {TOPIC_DESCRIPTION_MIN}-{TOPIC_DESCRIPTION_MAX} characters describing what belongs in the topic"
            )
        just = " ".join(justification.split())
        if len(just) < TOPIC_JUSTIFICATION_MIN:
            raise StoreError(
                f"justification must be at least {TOPIC_JUSTIFICATION_MIN} characters explaining why no existing topic fits"
            )
        existing = self.conn.execute("SELECT 1 FROM topics WHERE tenant = ? AND name = ?", (tenant, slug)).fetchone()
        if existing:
            raise StoreError(f"topic '{slug}' already exists; use it instead of creating a duplicate")
        near = self.similar_topics(tenant, slug, desc)
        # A near-duplicate counts as named only as a whole slug, not as part of a longer word.
        unaddressed = [h["name"] for h in near if not re.search(r"(?<![a-z0-9-])" + re.escape(h["name"]) + r"(?![a-z0-9-])", just.lower())]
        if unaddressed:
            listing = "; ".join(f"'{h['name']}' ({h['description']})" for h in near if h["name"] in unaddressed)
            raise StoreError(
                f"topic '{slug}' looks close to existing topic(s): {listing}. "
                "Either use one of them, or resubmit with a justification that names each of these topics "
                "and states what would belong here but not there."
            )
        self.conn.execute(
            "INSERT INTO topics (tenant, name, description, justification, created_at) VALUES (?, ?, ?, ?, ?)",
            (tenant, slug, desc, just, fmt(now)),
        )
        return {"name": slug, "description": desc, "created_at": fmt(now), "compared_against": [h["name"] for h in near]}

    @_synchronized
    def suggest_topics(self, tenant: str, text: str, limit: int = 5) -> list[dict]:
        """Existing topics that could cover a proposed memory. Call before create_topic.

        Scores every topic of the tenant against ``text`` (the summary and/or description you are about to
        file) two ways, mixed half and half: word overlap between the text and the topic's name and
        description (stopwords removed, crude stemming), and FTS evidence — of the tenant's active
        memories that textually match ``text`` (top 20 by bm25), how many sit in the topic. Returns
        [{name, description, score, why, active_count}] best first, only score > 0, at most ``limit``.
        """
        seen: dict[str, str] = {}
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if tok not in _STOPWORDS and len(tok) > 1:
                seen.setdefault(_stem(tok), tok)
        topics = self._topic_rows(tenant)
        if not topics or not seen:
            return []
        now_s = fmt(utcnow())
        hits: dict[int, int] = {}
        n_hits = 0
        expr = fts_query(text)
        if expr:
            ids = [
                int(r["id"])
                for r in self.conn.execute(
                    "SELECT m.id FROM memories_fts f JOIN memories m ON m.id = f.rowid"
                    " WHERE memories_fts MATCH ? AND m.tenant = ? AND m.invalidated_at IS NULL"
                    " AND (m.expires_at IS NULL OR m.expires_at > ?) ORDER BY rank LIMIT 20",
                    (expr, tenant, now_s),
                ).fetchall()
            ]
            n_hits = len(ids)
            if ids:
                placeholders = ",".join("?" for _ in ids)
                for r in self.conn.execute(
                    f"SELECT topic_id, COUNT(*) AS n FROM memory_topics WHERE memory_id IN ({placeholders}) GROUP BY topic_id", ids
                ):
                    hits[int(r["topic_id"])] = int(r["n"])
        active = {
            int(r["topic_id"]): int(r["n"])
            for r in self.conn.execute(
                "SELECT mt.topic_id AS topic_id, COUNT(*) AS n FROM memory_topics mt JOIN memories m ON m.id = mt.memory_id"
                " WHERE m.tenant = ? AND m.invalidated_at IS NULL AND (m.expires_at IS NULL OR m.expires_at > ?)"
                " GROUP BY mt.topic_id",
                (tenant, now_s),
            )
        }
        out = []
        for t in topics:
            topic_tokens = {_stem(tok) for tok in t["name"].split("-")}
            topic_tokens |= {_stem(tok) for tok in re.findall(r"[a-z0-9]+", t["description"].lower()) if tok not in _STOPWORDS}
            shared = seen.keys() & topic_tokens
            score = 0.5 * len(shared) / len(seen) + 0.5 * hits.get(t["id"], 0) / max(1, n_hits)
            if score <= 0:
                continue
            why = []
            if shared:
                why.append("shares words: " + ", ".join(sorted(seen[s] for s in shared)[:3]))
            if hits.get(t["id"]):
                why.append(f"{hits[t['id']]} matching memories")
            out.append(
                {
                    "name": t["name"],
                    "description": t["description"],
                    "score": round(score, 3),
                    "why": "; ".join(why),
                    "active_count": active.get(t["id"], 0),
                }
            )
        out.sort(key=lambda s: (-s["score"], s["name"]))
        return out[:limit]

    @_synchronized
    def merge_topics(self, tenant: str, source: str, target: str, reason: str, now: datetime | None = None) -> dict:
        """Fold topic ``source`` into ``target`` to repair topic drift. Call instead of writing near-duplicates.

        Every memory of ``source`` not already in ``target`` moves over (each move bumps the memory's
        revision with an 'edit:topics' note); memories already in the target are left alone so they keep
        their minimum topic count. The source topic is not deleted: it is marked merged, disappears from
        the topic list, suggestions and the graph, and writes naming it are redirected to the target.
        """
        now = now or utcnow()
        reason = validate_reason(reason, "reason")
        src, tgt = source.strip().lower(), target.strip().lower()
        if src == tgt:
            raise StoreError(f"cannot merge topic '{src}' into itself; name two different topics")
        srow = self._topic_or_merged(tenant, src, "source")
        trow = self._topic_or_merged(tenant, tgt, "target")
        self._begin()
        try:
            memberships = [int(r["memory_id"]) for r in self.conn.execute(
                "SELECT memory_id FROM memory_topics WHERE topic_id = ? AND removed_at IS NULL", (srow["id"],)
            ).fetchall()]
            in_target = {int(r["memory_id"]) for r in self.conn.execute(
                "SELECT memory_id FROM memory_topics WHERE topic_id = ? AND removed_at IS NULL", (trow["id"],)
            ).fetchall()}
            moved_ids = [mid for mid in memberships if mid not in in_target]
            note = f"merged topic {src} into {tgt}: {reason}"
            # Membership is versioned: close the source row and open a target row, so an
            # as_of read from before the merge still shows the memory under the old topic.
            self.conn.execute(
                "UPDATE memory_topics SET removed_at = ? WHERE topic_id = ? AND removed_at IS NULL", (fmt(now), srow["id"])
            )
            for mid in moved_ids:
                self.conn.execute(
                    "INSERT OR REPLACE INTO memory_topics (memory_id, topic_id, added_at) VALUES (?, ?, ?)", (mid, trow["id"], fmt(now))
                )
                self.conn.execute(
                    "UPDATE memories SET updated_at = ?, revision = revision + 1 WHERE id = ?", (fmt(now), mid)
                )
                self._record_revision(mid, "edit:topics", note, now)
                self._fts_upsert(mid)
            self.conn.execute("UPDATE topics SET merged_into = ?, merged_at = ? WHERE id = ?", (trow["id"], fmt(now), srow["id"]))
            self._commit()
        except Exception:
            self._rollback()
            raise
        return {
            "source": src,
            "target": tgt,
            "moved": len(moved_ids),
            "already_in_target": len(memberships) - len(moved_ids),
            "merged_at": fmt(now),
        }

    def _topic_or_merged(self, tenant: str, name: str, role: str) -> sqlite3.Row:
        row = self.conn.execute(
            "SELECT t.id, t.name, t.merged_at, s.name AS successor FROM topics t LEFT JOIN topics s ON s.id = t.merged_into"
            " WHERE t.tenant = ? AND t.name = ?",
            (tenant, name),
        ).fetchone()
        if row is None:
            raise StoreError(
                f"{role} topic '{name}' does not exist; call list_topics, or create_topic if nothing fits"
            )
        if row["merged_at"] is not None:
            raise StoreError(f"topic '{name}' was merged into '{row['successor']}' on {row['merged_at']}; use '{row['successor']}'")
        return row

    def _resolve_topics(self, tenant: str, names: Iterable[str]) -> list[sqlite3.Row]:
        wanted: list[str] = []
        for n in names:
            slug = n.strip().lower()
            if slug and slug not in wanted:
                wanted.append(slug)
        if len(wanted) < MIN_TOPICS_PER_MEMORY:
            raise StoreError(
                f"a memory needs at least {MIN_TOPICS_PER_MEMORY} distinct topics (got {len(wanted)}); "
                "call list_topics to pick existing ones or create_topic to add one"
            )
        rows = self._topic_rows(tenant)
        by_name = {r["name"]: r for r in rows}
        missing = [w for w in wanted if w not in by_name]
        if missing:
            hints = []
            for m in missing:
                merged = self.conn.execute(
                    "SELECT t.merged_at, s.name AS successor FROM topics t JOIN topics s ON s.id = t.merged_into"
                    " WHERE t.tenant = ? AND t.name = ? AND t.merged_into IS NOT NULL",
                    (tenant, m),
                ).fetchone()
                if merged is not None:
                    raise StoreError(
                        f"topic '{m}' was merged into '{merged['successor']}' on {merged['merged_at']}; use '{merged['successor']}'"
                    )
                close = difflib.get_close_matches(m, list(by_name), n=3, cutoff=0.5)
                hints.append(f"'{m}'" + (f" (did you mean {', '.join(close)}?)" if close else ""))
            raise StoreError(
                "unknown topic(s): " + ", ".join(hints) + ". Topics are a strict list: call list_topics, "
                "or create_topic with a name, description and justification."
            )
        return [by_name[w] for w in wanted]

    # -- memories: write ----------------------------------------------------

    def _fts_upsert(self, memory_id: int) -> None:
        row = self.conn.execute("SELECT summary, body FROM memories WHERE id = ?", (memory_id,)).fetchone()
        topics = " ".join(self._topic_names(memory_id))
        self.conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (memory_id,))
        self.conn.execute(
            "INSERT INTO memories_fts (rowid, summary, topics, body) VALUES (?, ?, ?, ?)",
            (memory_id, row["summary"], topics.replace("-", " ") + " " + topics, row["body"]),
        )

    def _embedding_text(self, memory_id: int) -> str:
        row = self.conn.execute("SELECT summary, body FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return row["summary"] + " | " + " | ".join(self._topic_names(memory_id)) + " | " + row["body"][:500]

    def _embed_after_commit(self, memory_id: int) -> None:
        if self.embedder is None:
            return
        text = self._embedding_text(memory_id)
        text_hash = hashlib.sha256(text.encode()).hexdigest()
        try:
            existing = self.conn.execute("SELECT model, dim, text_hash FROM memory_embeddings WHERE memory_id = ?", (memory_id,)).fetchone()
            if (
                existing
                and existing["model"] == self.embedder.model
                and (not self.embedder.dim or existing["dim"] == self.embedder.dim)
                and existing["text_hash"] == text_hash
            ):
                return
            vector = self.embedder.embed([text])[0]
            dim = len(vector)
            self.conn.execute(
                "INSERT OR REPLACE INTO memory_embeddings (memory_id, model, dim, vector, text_hash, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (memory_id, self.embedder.model, dim, vector_blob(vector), text_hash, fmt(utcnow())),
            )
        except Exception:
            # Embedding is deliberately best-effort after commit; the next backfill can retry it.
            self.conn.execute("DELETE FROM memory_embeddings WHERE memory_id = ?", (memory_id,))

    def _topic_names(self, memory_id: int, at: datetime | None = None) -> list[str]:
        """Topic names on the memory now, or — with ``at`` — those it carried then."""
        live = "mt.removed_at IS NULL" if at is None else "mt.added_at <= ? AND (mt.removed_at IS NULL OR mt.removed_at > ?)"
        params = (memory_id,) if at is None else (memory_id, fmt(at), fmt(at))
        return [
            r["name"]
            for r in self.conn.execute(
                f"SELECT t.name FROM memory_topics mt JOIN topics t ON t.id = mt.topic_id"
                f" WHERE mt.memory_id = ? AND {live} ORDER BY t.name",
                params,
            )
        ]

    def _record_revision(self, memory_id: int, kind: str, note: str | None, now: datetime) -> None:
        row = self.conn.execute("SELECT revision, summary, body, expires_at FROM memories WHERE id = ?", (memory_id,)).fetchone()
        topics = ",".join(self._topic_names(memory_id))
        self.conn.execute(
            "INSERT INTO memory_revisions (memory_id, revision, change_kind, note, summary, body, expires_at, topics, changed_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (memory_id, row["revision"], kind, note, row["summary"], row["body"], row["expires_at"], topics, fmt(now)),
        )

    @_synchronized
    def write_memory(
        self,
        tenant: str,
        summary: str,
        body: str,
        topics: Iterable[str],
        expires_at: str | None = None,
        confidence: str = "stated",
        links: Iterable[tuple[int, str]] = (),
        now: datetime | None = None,
    ) -> dict:
        now = now or utcnow()
        summary = validate_summary(summary)
        body = validate_body(body)
        if confidence not in CONFIDENCE:
            raise StoreError(f"confidence must be one of {', '.join(CONFIDENCE)}")
        expiry = parse_expiry(expires_at, now)
        topic_rows = self._resolve_topics(tenant, topics)
        link_list = list(links)
        for _, rel in link_list:
            if rel not in RELATIONS:
                raise StoreError(f"relation {rel!r} is not one of {', '.join(RELATIONS)}")
        self._begin()
        try:
            cur = self.conn.execute(
                "INSERT INTO memories (tenant, summary, body, confidence, created_at, updated_at, expires_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (tenant, summary, body, confidence, fmt(now), fmt(now), expiry),
            )
            mid = int(cur.lastrowid)
            self.conn.executemany(
                "INSERT INTO memory_topics (memory_id, topic_id, added_at) VALUES (?, ?, ?)",
                [(mid, r["id"], fmt(now)) for r in topic_rows],
            )
            for target, rel in link_list:
                self._link(tenant, mid, target, rel, now)
            self._record_revision(mid, "create", None, now)
            self._fts_upsert(mid)
            self._commit()
        except Exception:
            self._rollback()
            raise
        self._embed_after_commit(mid)
        return self.read_memory(tenant, mid, now=now)

    def _get(self, tenant: str, memory_id: int) -> sqlite3.Row:
        row = self.conn.execute("SELECT * FROM memories WHERE id = ? AND tenant = ?", (memory_id, tenant)).fetchone()
        if row is None:
            raise StoreError(f"memory {memory_id} does not exist; use search_memories to find ids")
        return row

    def _require_writable(self, row: sqlite3.Row) -> None:
        if row["invalidated_at"]:
            raise StoreError(
                f"memory {row['id']} was invalidated at {row['invalidated_at']} ({row['invalidation_reason']}); "
                "invalidated memories are frozen. Write a new memory instead."
            )

    @_synchronized
    def edit_memory(
        self,
        tenant: str,
        memory_id: int,
        old: str | None = None,
        new: str | None = None,
        replace_all: bool = False,
        summary: str | None = None,
        expires_at: str | None = None,
        add_topics: Iterable[str] = (),
        remove_topics: Iterable[str] = (),
        note: str | None = None,
        now: datetime | None = None,
    ) -> dict:
        now = now or utcnow()
        row = self._get(tenant, memory_id)
        self._require_writable(row)
        body = row["body"]
        changed = []
        if old is not None or new is not None:
            if old is None or new is None:
                raise StoreError("old and new must be given together for an exact-string body edit")
            if not old:
                raise StoreError("old must not be empty")
            count = body.count(old)
            if count == 0:
                raise StoreError("old text not found in body; read_memory and copy it exactly, including whitespace")
            if count > 1 and not replace_all:
                raise StoreError(f"old text appears {count} times; make it unique or pass replace_all=true")
            body = validate_body(body.replace(old, new) if replace_all else body.replace(old, new, 1))
            changed.append("body")
        new_summary = row["summary"]
        if summary is not None:
            new_summary = validate_summary(summary)
            changed.append("summary")
        new_expiry = row["expires_at"]
        if expires_at is not None:
            new_expiry = parse_expiry(expires_at, now)
            changed.append("expires_at")
        add = [t.strip().lower() for t in add_topics if t.strip()]
        remove = {t.strip().lower() for t in remove_topics if t.strip()}
        dropped: list[str] = []
        added_rows: list[sqlite3.Row] = []
        if add or remove:
            current = self._topic_names(memory_id)
            # Removing and re-adding the same topic in one call cancels out instead of churning rows.
            dropped = [t for t in current if t in remove and t not in add]
            added = {t for t in add if t not in current}
            final = [t for t in current if t not in dropped] + sorted(added)
            topic_rows = self._resolve_topics(tenant, final)  # enforces >= MIN and existence
            added_rows = [r for r in topic_rows if r["name"] in added]
            changed.append("topics")
        if not changed:
            raise StoreError("nothing to change: give old/new, summary, expires_at, add_topics or remove_topics")
        self._begin()
        try:
            self.conn.execute(
                "UPDATE memories SET body = ?, summary = ?, expires_at = ?, updated_at = ?, revision = revision + 1 WHERE id = ?",
                (body, new_summary, new_expiry, fmt(now), memory_id),
            )
            if add or remove:
                for name in dropped:
                    self.conn.execute(
                        "UPDATE memory_topics SET removed_at = ? WHERE memory_id = ? AND removed_at IS NULL"
                        " AND topic_id IN (SELECT id FROM topics WHERE tenant = ? AND name = ?)",
                        (fmt(now), memory_id, tenant, name),
                    )
                self.conn.executemany(
                    "INSERT OR REPLACE INTO memory_topics (memory_id, topic_id, added_at, removed_at) VALUES (?, ?, ?, NULL)",
                    [(memory_id, r["id"], fmt(now)) for r in added_rows],
                )
            self._record_revision(memory_id, "edit:" + "+".join(changed), note, now)
            self._fts_upsert(memory_id)
            self._commit()
        except Exception:
            self._rollback()
            raise
        self._embed_after_commit(memory_id)
        return self.read_memory(tenant, memory_id, now=now)

    @_synchronized
    def append_memory(
        self,
        tenant: str,
        memory_id: int,
        text: str,
        extend_expiry_to: str | None = None,
        now: datetime | None = None,
    ) -> dict:
        now = now or utcnow()
        row = self._get(tenant, memory_id)
        self._require_writable(row)
        addition = text.strip("\n")
        if not addition.strip():
            raise StoreError("text to append must not be empty")
        body = validate_body(row["body"].rstrip("\n") + "\n\n" + addition)
        expiry = row["expires_at"]
        if extend_expiry_to is not None and expiry is not None:
            # Only ever lengthen life: a durable memory (no expiry) stays durable,
            # 'never' lifts an expiry, and an earlier date than the current one is ignored.
            requested = parse_expiry(extend_expiry_to, now)
            if requested is None or requested > expiry:
                expiry = requested
        self._begin()
        try:
            self.conn.execute(
                "UPDATE memories SET body = ?, expires_at = ?, updated_at = ?, revision = revision + 1 WHERE id = ?",
                (body, expiry, fmt(now), memory_id),
            )
            self._record_revision(memory_id, "append", None, now)
            self._fts_upsert(memory_id)
            self._commit()
        except Exception:
            self._rollback()
            raise
        self._embed_after_commit(memory_id)
        return self.read_memory(tenant, memory_id, now=now)

    @_synchronized
    def invalidate_memory(
        self,
        tenant: str,
        memory_id: int,
        reason: str,
        superseded_by: int | None = None,
        now: datetime | None = None,
    ) -> dict:
        now = now or utcnow()
        row = self._get(tenant, memory_id)
        if row["invalidated_at"]:
            raise StoreError(f"memory {memory_id} is already invalidated ({row['invalidation_reason']})")
        reason = validate_reason(reason, "reason")
        if superseded_by is not None:
            if superseded_by == memory_id:
                raise StoreError("a memory cannot supersede itself")
            succ = self._get(tenant, superseded_by)
            if succ["invalidated_at"]:
                raise StoreError(f"superseded_by memory {superseded_by} is itself invalidated")
        self._begin()
        try:
            self.conn.execute(
                "UPDATE memories SET invalidated_at = ?, invalidation_reason = ?, superseded_by = ?, updated_at = ?,"
                " revision = revision + 1 WHERE id = ?",
                (fmt(now), reason, superseded_by, fmt(now), memory_id),
            )
            if superseded_by is not None:
                self._link(tenant, superseded_by, memory_id, "supersedes", now)
            self._record_revision(memory_id, "invalidate", reason, now)
            self._commit()
        except Exception:
            self._rollback()
            raise
        return self.read_memory(tenant, memory_id, now=now)

    # -- links --------------------------------------------------------------

    def _link(self, tenant: str, from_id: int, to_id: int, relation: str, now: datetime) -> bool:
        """Insert the edge; returns False when it already existed."""
        if relation not in RELATIONS:
            raise StoreError(f"relation {relation!r} is not one of {', '.join(RELATIONS)}")
        if from_id == to_id:
            raise StoreError("a memory cannot link to itself")
        self._get(tenant, from_id)
        self._get(tenant, to_id)
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO memory_links (from_id, to_id, relation, created_at) VALUES (?, ?, ?, ?)",
            (from_id, to_id, relation, fmt(now)),
        )
        return cur.rowcount == 1

    @_synchronized
    def link_memories(self, tenant: str, from_id: int, to_id: int, relation: str, now: datetime | None = None) -> dict:
        now = now or utcnow()
        self._begin()
        try:
            created = self._link(tenant, from_id, to_id, relation, now)
            if created:  # idempotent: a repeat call leaves revision and audit log untouched
                self.conn.execute(
                    "UPDATE memories SET updated_at = ?, revision = revision + 1 WHERE id = ?", (fmt(now), from_id)
                )
                self._record_revision(from_id, "link", f"{relation} -> {to_id}", now)
            self._commit()
        except Exception:
            self._rollback()
            raise
        return {"from": from_id, "relation": relation, "to": to_id, "created": created}

    def _links_of(self, memory_id: int, at: datetime | None = None) -> list[dict]:
        """Typed links touching a memory; with ``at``, only links that existed then."""
        at_s = fmt(at) if at else "9999-12-31T23:59:59Z"
        rows = self.conn.execute(
            """
            SELECT l.from_id, l.to_id, l.relation, m.summary AS other_summary, m.invalidated_at, m.expires_at
            FROM memory_links l
            JOIN memories m ON m.id = CASE WHEN l.from_id = ? THEN l.to_id ELSE l.from_id END
            WHERE (l.from_id = ? OR l.to_id = ?) AND l.created_at <= ?
            ORDER BY l.created_at
            """,
            (memory_id, memory_id, memory_id, at_s),
        ).fetchall()
        out = []
        for r in rows:
            outbound = r["from_id"] == memory_id
            out.append(
                {
                    "direction": "out" if outbound else "in",
                    "relation": r["relation"],
                    "id": r["to_id"] if outbound else r["from_id"],
                    "summary": r["other_summary"],
                }
            )
        return out

    # -- memories: read -----------------------------------------------------

    def _snapshot(self, row: sqlite3.Row, at: datetime) -> dict:
        """The memory's summary/body/expiry/topics as they stood at ``at``.

        Rows changed after ``at`` are reconstructed from the latest revision
        recorded at or before it, so time travel sees what was true then, not
        what the row says now. Topic membership comes from the versioned
        memory_topics rows (added_at/removed_at).
        """
        at_s = fmt(at)
        snap = {"summary": row["summary"], "body": row["body"], "expires_at": row["expires_at"], "revision": row["revision"]}
        if row["updated_at"] > at_s:
            rev = self.conn.execute(
                "SELECT revision, summary, body, expires_at FROM memory_revisions"
                " WHERE memory_id = ? AND changed_at <= ? ORDER BY revision DESC LIMIT 1",
                (row["id"], at_s),
            ).fetchone()
            if rev is not None:
                snap = dict(rev)
        snap["topics"] = self._topic_names(row["id"], at)
        return snap

    @staticmethod
    def _status_at(row: sqlite3.Row, expires_at: str | None, at: datetime) -> str:
        at_s = fmt(at)
        if row["invalidated_at"] and row["invalidated_at"] <= at_s:
            return "superseded" if row["superseded_by"] else "invalidated"
        if expires_at and expires_at <= at_s:
            return "expired"
        return "active"

    def _status(self, row: sqlite3.Row, at: datetime) -> str:
        return self._status_at(row, self._snapshot(row, at)["expires_at"], at)

    @staticmethod
    def _visible(status: str, include_expired: bool, include_invalidated: bool) -> bool:
        if status == "active":
            return True
        if status == "expired":
            return include_expired
        return include_invalidated

    @_synchronized
    def read_memory(
        self,
        tenant: str,
        memory_id: int,
        include_history: bool = False,
        as_of: str | None = None,
        now: datetime | None = None,
    ) -> dict:
        now = now or utcnow()
        at = parse_when(as_of, now) if as_of else now
        row = self._get(tenant, memory_id)
        if row["created_at"] > fmt(at):
            raise StoreError(f"memory {memory_id} did not exist yet at {fmt(at)} (created {row['created_at']})")
        snap = self._snapshot(row, at)
        out = {
            "id": row["id"],
            "as_of": fmt(at),
            "status": self._status_at(row, snap["expires_at"], at),
            "summary": snap["summary"],
            "topics": snap["topics"],
            "confidence": row["confidence"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "expires_at": snap["expires_at"],
            "revision": snap["revision"],
            "body": snap["body"],
            "links": self._links_of(memory_id, at),
        }
        if row["invalidated_at"] and row["invalidated_at"] <= fmt(at):
            out["invalidated_at"] = row["invalidated_at"]
            out["invalidation_reason"] = row["invalidation_reason"]
            out["superseded_by"] = row["superseded_by"]
        if include_history:
            out["history"] = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT revision, change_kind, note, changed_at, summary, expires_at FROM memory_revisions"
                    " WHERE memory_id = ? ORDER BY revision",
                    (memory_id,),
                )
            ]
        return out

    @_synchronized
    def history(self, tenant: str, memory_id: int) -> list[dict]:
        self._get(tenant, memory_id)
        return [
            {**dict(r), "topics": [t for t in (r["topics"] or "").split(",") if t]}
            for r in self.conn.execute(
                "SELECT revision, change_kind, note, changed_at, summary, body, expires_at, topics FROM memory_revisions"
                " WHERE memory_id = ? ORDER BY revision",
                (memory_id,),
            )
        ]

    @_synchronized
    def has_body_prefix(self, tenant: str, prefix: str) -> bool:
        """True when any memory of ``tenant`` has a body starting with ``prefix``.

        Exists for idempotent imports (the basic-memory importer tags each note
        with a source marker line and asks this before re-importing), so callers
        never reach into the connection from outside.
        """
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        row = self.conn.execute(
            "SELECT 1 FROM memories WHERE tenant = ? AND body LIKE ? ESCAPE '\\' LIMIT 1",
            (tenant, escaped + "%"),
        ).fetchone()
        return row is not None

    @_synchronized
    def search_memories(
        self,
        tenant: str,
        query: str | None = None,
        topics: Iterable[str] = (),
        as_of: str | None = None,
        include_expired: bool = False,
        include_invalidated: bool = False,
        scope: str = "summary",
        expand: bool = False,
        limit: int = 20,
        now: datetime | None = None,
    ) -> dict:
        """Rank memories by summary + topics (bm25), filtered to what was valid at ``as_of``.

        ``scope='full'`` also matches on body. ``expand`` adds one hop of linked
        memories for the top hits (marked ``via``) so a result set reads like a
        neighbourhood rather than a list.
        """
        now = now or utcnow()
        at = parse_when(as_of, now) if as_of else now
        at_s = fmt(at)
        if scope not in ("summary", "full"):
            raise StoreError("scope must be 'summary' or 'full'")
        wanted = [t.strip().lower() for t in topics if t.strip()]
        params: list = [tenant]
        where = ["m.tenant = ?", "m.created_at <= ?"]
        params.append(at_s)
        if not include_expired and not as_of:
            # With an explicit as_of the expiry that mattered is the one in force
            # then, which only the revision snapshot knows; filter after fetching.
            where.append("(m.expires_at IS NULL OR m.expires_at > ?)")
            params.append(at_s)
        if not include_invalidated:
            where.append("(m.invalidated_at IS NULL OR m.invalidated_at > ?)")
            params.append(at_s)
        if wanted:
            placeholders = ",".join("?" for _ in wanted)
            where.append(
                f"m.id IN (SELECT mt.memory_id FROM memory_topics mt JOIN topics t ON t.id = mt.topic_id"
                f" WHERE t.tenant = m.tenant AND mt.removed_at IS NULL AND t.name IN ({placeholders}))"
            )
            params.extend(wanted)
        expr = fts_query(query) if query else ""
        # Without as_of the SQL predicates are exact and LIMIT can run in SQL.
        # With as_of, lifecycle is only known after the snapshot, so fetch every
        # candidate and paginate after filtering (-1 = no SQL limit).
        hybrid = self.embedder is not None and bool(query and query.strip())
        fetch = -1 if as_of else (max(limit * 4, 50) if hybrid else limit + 1)
        if expr:
            weights = "10.0, 6.0, 0.0" if scope == "summary" else "10.0, 6.0, 1.0"
            sql = (
                f"SELECT m.*, bm25(memories_fts, {weights}) AS rank FROM memories_fts f"
                " JOIN memories m ON m.id = f.rowid WHERE memories_fts MATCH ? AND "
                + " AND ".join(where)
                + " ORDER BY rank, m.updated_at DESC LIMIT ?"
            )
            rows = self.conn.execute(sql, [expr, *params, fetch]).fetchall()
            if scope == "summary":
                # bm25 weight 0 on body still lets a body-only hit through the MATCH; drop those.
                rows = [r for r in rows if r["rank"] < 0]
        else:
            sql = "SELECT m.*, 0 AS rank FROM memories m WHERE " + " AND ".join(where) + " ORDER BY m.updated_at DESC LIMIT ?"
            rows = self.conn.execute(sql, [*params, fetch]).fetchall()
        # The SQL predicates use the current row; re-check against the snapshot
        # at ``at`` so an expiry that was later changed still reads as it was.
        eligible = [
            r
            for r in rows
            if self._visible(self._status_at(r, self._snapshot(r, at)["expires_at"], at), include_expired, include_invalidated)
        ]
        ranking = "recency" if not expr else "bm25"
        score_by_id = {}
        if hybrid:
            try:
                query_vector = self.embedder.embed([query])[0]
                candidate_sql = "SELECT m.* FROM memories m WHERE " + " AND ".join(where)
                # This intentionally scans eligible memories in Python; it is simple and acceptable below roughly 50k memories.
                candidates = self.conn.execute(candidate_sql, params).fetchall()
                candidates = [
                    r
                    for r in candidates
                    if self._visible(self._status_at(r, self._snapshot(r, at)["expires_at"], at), include_expired, include_invalidated)
                ]
                cosine_rows = []
                norm_a = sum(value * value for value in query_vector) ** 0.5
                for candidate in candidates:
                    stored = self.conn.execute("SELECT vector FROM memory_embeddings WHERE memory_id = ?", (candidate["id"],)).fetchone()
                    if stored is None:
                        continue
                    vector = blob_vector(stored["vector"])
                    norm_b = sum(value * value for value in vector) ** 0.5
                    cosine = (
                        sum(a * b for a, b in zip(query_vector, vector, strict=True)) / (norm_a * norm_b)
                        if norm_a and norm_b
                        else 0.0
                    )
                    cosine_rows.append((cosine, candidate))
                cosine_rows.sort(key=lambda item: (-item[0], -item[1]["id"]))
                cosine_rows = cosine_rows[:50]
                bm25_rank = {row["id"]: index for index, row in enumerate(eligible, 1)}
                cosine_rank = {row["id"]: index for index, (_, row) in enumerate(cosine_rows, 1)}
                ordered = {row["id"]: row for row in eligible}
                ordered.update({row["id"]: row for _, row in cosine_rows})
                eligible = sorted(ordered.values(), key=lambda row: -(
                    1 / (60 + bm25_rank.get(row["id"], 10**9)) + 1 / (60 + cosine_rank.get(row["id"], 10**9))
                ))
                score_by_id = {
                    row["id"]: 1 / (60 + bm25_rank.get(row["id"], 10**9))
                    + 1 / (60 + cosine_rank.get(row["id"], 10**9))
                    for row in eligible
                }
                ranking = "hybrid"
            except Exception:
                hybrid = False
        results = []
        for row in eligible:
            brief = self._brief(row, at)
            if ranking == "hybrid":
                brief["score"] = score_by_id[row["id"]]
            results.append(brief)
        truncated = len(results) > limit
        results = results[:limit]
        if expand and results:
            seen = {r["id"] for r in results}
            extra = []
            for r in results[: min(5, len(results))]:
                for link in self._links_of(r["id"], at):
                    if link["id"] in seen:
                        continue
                    seen.add(link["id"])
                    other = self._get(tenant, link["id"])
                    if other["created_at"] > at_s:
                        continue
                    brief = self._brief(other, at)
                    if not self._visible(brief["status"], include_expired, include_invalidated):
                        continue
                    brief["via"] = {"id": r["id"], "relation": link["relation"], "direction": link["direction"]}
                    extra.append(brief)
            results.extend(extra)
        return {
            "as_of": at_s,
            "query": expr or None,
            "results": results,
            "truncated": truncated,
            "ranking": ranking,
        }

    @_synchronized
    def backfill_embeddings(self, tenant: str | None = None, limit: int = 500) -> dict:
        if self.embedder is None:
            return {"embedded": 0, "skipped": 0, "failed": 0}
        params = []
        sql = "SELECT id FROM memories"
        if tenant is not None:
            sql += " WHERE tenant = ?"
            params.append(tenant)
        sql += " ORDER BY id LIMIT ?"
        rows = self.conn.execute(sql, [*params, limit]).fetchall()
        embedded = skipped = failed = 0
        for row in rows:
            before = self.conn.execute("SELECT model, text_hash FROM memory_embeddings WHERE memory_id = ?", (row["id"],)).fetchone()
            self._embed_after_commit(row["id"])
            after = self.conn.execute("SELECT model, text_hash FROM memory_embeddings WHERE memory_id = ?", (row["id"],)).fetchone()
            if after is None:
                failed += 1
            elif before and before["model"] == after["model"] and before["text_hash"] == after["text_hash"]:
                skipped += 1
            else:
                embedded += 1
        return {"embedded": embedded, "skipped": skipped, "failed": failed}

    def _brief(self, row: sqlite3.Row, at: datetime) -> dict:
        links = self._links_of(row["id"], at)
        snap = self._snapshot(row, at)
        status = self._status_at(row, snap["expires_at"], at)
        return {
            "id": row["id"],
            "status": status,
            "summary": snap["summary"],
            "topics": snap["topics"],
            "confidence": row["confidence"],
            "created_at": row["created_at"],
            "expires_at": snap["expires_at"],
            "superseded_by": row["superseded_by"] if status == "superseded" else None,
            "link_count": len(links),
        }

    @_synchronized
    def expiring(self, tenant: str, within: str = "7d", now: datetime | None = None) -> list[dict]:
        now = now or utcnow()
        horizon = fmt(parse_when(within, now))
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE tenant = ? AND invalidated_at IS NULL AND expires_at IS NOT NULL"
            " AND expires_at > ? AND expires_at <= ? ORDER BY expires_at",
            (tenant, fmt(now), horizon),
        ).fetchall()
        return [self._brief(r, now) for r in rows]

    # -- graph --------------------------------------------------------------

    @_synchronized
    def graph(
        self,
        tenant: str,
        topic: str | None = None,
        memory_id: int | None = None,
        depth: int = 1,
        include_inactive: bool = False,
        now: datetime | None = None,
    ) -> dict:
        """Return {nodes, edges, mermaid} for one of three views.

        * no args:     topic graph (nodes = topics, edges = co-occurrence counts)
        * topic:       that topic's memories plus their typed links and sibling topics
        * memory_id:   BFS over typed links up to ``depth`` hops, with topic nodes attached
        """
        now = now or utcnow()
        if topic and memory_id:
            raise StoreError("give either topic or memory_id, not both")
        nodes: dict[str, dict] = {}
        edges: list[dict] = []

        def add_topic_node(name: str, count: int | None = None) -> str:
            key = f"topic:{name}"
            nodes.setdefault(key, {"id": key, "kind": "topic", "label": name, **({"memory_count": count} if count is not None else {})})
            return key

        def add_memory_node(row: sqlite3.Row) -> str:
            key = f"m{row['id']}"
            nodes.setdefault(
                key,
                {
                    "id": key,
                    "kind": "memory",
                    "label": row["summary"],
                    "status": self._status(row, now),
                    "created_at": row["created_at"],
                    "expires_at": row["expires_at"],
                },
            )
            return key

        def active_clause() -> str:
            return "" if include_inactive else " AND m.invalidated_at IS NULL AND (m.expires_at IS NULL OR m.expires_at > :now)"

        if memory_id is None and topic is None:
            for t in self.list_topics(tenant, now=now):
                add_topic_node(t["name"], t["active_count"] if not include_inactive else t["memory_count"])
            rows = self.conn.execute(
                f"""
                SELECT a.name AS a, b.name AS b, COUNT(*) AS n
                FROM memory_topics x JOIN memory_topics y ON x.memory_id = y.memory_id AND x.topic_id < y.topic_id
                JOIN topics a ON a.id = x.topic_id JOIN topics b ON b.id = y.topic_id
                JOIN memories m ON m.id = x.memory_id
                WHERE x.removed_at IS NULL AND y.removed_at IS NULL AND a.tenant = :tenant
                  AND a.merged_into IS NULL AND b.merged_into IS NULL {active_clause()}
                GROUP BY a.name, b.name ORDER BY n DESC, a.name, b.name
                """,
                {"tenant": tenant, "now": fmt(now)},
            ).fetchall()
            for r in rows:
                edges.append({"from": f"topic:{r['a']}", "to": f"topic:{r['b']}", "relation": "co-occurs", "weight": r["n"]})
        elif topic is not None:
            slug = topic.strip().lower()
            trow = self.conn.execute("SELECT id FROM topics WHERE tenant = ? AND name = ?", (tenant, slug)).fetchone()
            if trow is None:
                raise StoreError(f"topic '{slug}' does not exist; call list_topics")
            root = add_topic_node(slug)
            rows = self.conn.execute(
                f"SELECT m.* FROM memories m JOIN memory_topics mt ON mt.memory_id = m.id"
                f" WHERE mt.topic_id = :tid AND mt.removed_at IS NULL {active_clause()} ORDER BY m.created_at",
                {"tid": trow["id"], "now": fmt(now)},
            ).fetchall()
            ids = set()
            for r in rows:
                key = add_memory_node(r)
                ids.add(r["id"])
                edges.append({"from": root, "to": key, "relation": "has"})
                for other in self._topic_names(r["id"]):
                    if other != slug:
                        edges.append({"from": key, "to": add_topic_node(other), "relation": "in"})
            self._append_links(tenant, ids, nodes, edges, add_memory_node, now, include_inactive=include_inactive)
        else:
            start = self._get(tenant, memory_id)
            frontier = {start["id"]}
            seen = {start["id"]}
            add_memory_node(start)
            for _ in range(max(0, depth)):
                nxt = set()
                for mid in frontier:
                    for link in self._links_of(mid):
                        if link["id"] in seen:
                            continue
                        other = self._get(tenant, link["id"])
                        if not include_inactive and self._status(other, now) != "active":
                            continue
                        seen.add(link["id"])
                        nxt.add(link["id"])
                        add_memory_node(other)
                frontier = nxt
                if not frontier:
                    break
            self._append_links(tenant, seen, nodes, edges, add_memory_node, now, within=True)
            for mid in seen:
                for t in self._topic_names(mid):
                    edges.append({"from": f"m{mid}", "to": add_topic_node(t), "relation": "in"})
        return {"nodes": list(nodes.values()), "edges": edges, "mermaid": _mermaid(nodes, edges)}

    def _append_links(
        self,
        tenant: str,
        ids: set[int],
        nodes: dict,
        edges: list,
        add_memory_node,
        now: datetime,
        within: bool = False,
        include_inactive: bool = True,
    ) -> None:
        """Add typed-link edges touching ``ids``.

        ``within`` keeps only edges whose both ends are in ``ids``; otherwise an
        endpoint outside ``ids`` is pulled in, but only if it is active at ``now``
        unless ``include_inactive``.
        """
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT from_id, to_id, relation FROM memory_links WHERE from_id IN ({placeholders}) OR to_id IN ({placeholders})",
            [*ids, *ids],
        ).fetchall()
        for r in rows:
            if within and not (r["from_id"] in ids and r["to_id"] in ids):
                continue
            skip = False
            for mid in (r["from_id"], r["to_id"]):
                if f"m{mid}" not in nodes:
                    other = self._get(tenant, mid)
                    if not include_inactive and self._status(other, now) != "active":
                        skip = True
                        break
                    add_memory_node(other)
            if skip:
                continue
            edges.append({"from": f"m{r['from_id']}", "to": f"m{r['to_id']}", "relation": r["relation"]})


def _mermaid(nodes: dict[str, dict], edges: list[dict]) -> str:
    def nid(key: str) -> str:
        return re.sub(r"[^A-Za-z0-9_]", "_", key)

    def esc(text: str) -> str:
        return text.replace('"', "'")

    lines = ["graph LR"]
    for n in nodes.values():
        label = n["label"]
        if n["kind"] == "memory":
            label = f"m{n['id'][1:]}: {label[:60]}" + ("…" if len(label) > 60 else "")
            if n.get("status") != "active":
                label += f" [{n['status']}]"
            lines.append(f'    {nid(n["id"])}["{esc(label)}"]')
        else:
            count = n.get("memory_count")
            lines.append(f'    {nid(n["id"])}(["{esc(label)}{f" ({count})" if count is not None else ""}"])')
    for e in edges:
        label = e["relation"]
        if "weight" in e:
            label += f" x{e['weight']}"
        lines.append(f"    {nid(e['from'])} -->|{esc(label)}| {nid(e['to'])}")
    return "\n".join(lines)


def prime_catalog(store: Store, tenant: str, max_bytes: int = 4000) -> str:
    """One line per topic for the server instructions; truncated to ``max_bytes``."""
    lines = []
    size = 0
    for t in store.list_topics(tenant):
        line = f"- {t['name']}: {t['description']} ({t['active_count']} active)"
        size += len(line) + 1
        if size > max_bytes:
            lines.append("- … (more; call list_topics)")
            break
        lines.append(line)
    return "\n".join(lines)
