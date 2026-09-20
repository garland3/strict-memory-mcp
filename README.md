# strict-memory-mcp

An MCP server for durable memory with rules. It exists because a free-form
notebook drifts: notes get duplicated, go stale silently, and cannot say *when*
something was true. This server makes the model pay a little up front so that
retrieval stays useful months later.

## The policy

Every memory is **one fact**:

- starts with a **one-sentence summary** (15–240 chars, exactly one sentence)
  stating the claim; this is what search ranks
- has a Markdown **body** (up to 64 KB) for detail, evidence and caveats
- belongs to **at least two topics** from a strict, model-curated topic list
- gets a server-stamped **`created_at`**; the model may add an **`expires_at`**
  (`2026-12-31`, `7d`, `2w`, `6m`, `1y`) for facts that go stale
- carries a **confidence**: `observed`, `stated` (default) or `inferred`
- is **never deleted**. `invalidate_memory` retires it with a mandatory reason
  and an optional successor; every edit appends a revision row

Every topic is created through `create_topic` with a **name**, a
**description** and a **justification**. The server compares the new topic
against the existing list (name similarity, shared words, description overlap)
and refuses near-duplicates unless the justification names each of them and
says what would belong here but not there. Topics are cheap to reuse and costly
to fragment; the friction is on the fragmenting side.

All policy constants live at the top of `store.py`.

## Using it well

The server enforces the shape; this section is about judgment.

**When to write.** A memory earns its place when the user states a preference,
a decision *and its reason*, a stable fact about their environment, a person or
relationship, a recurring workflow, or a lesson learned after a failure. Do
not write transient task state, anything derivable from files in the repo,
secrets or credentials, or duplicates — search before writing.

**One memory, one fact.** The summary is the claim; the body holds the
evidence, context, caveats, and where the fact came from. Splitting compound
notes into one-fact memories keeps summaries rankable and expiry honest.

**Expiry.** Durable facts (preferences, people, architecture) get none.
Environment state that drifts — ports, versions, URLs, "currently working on"
— gets 30–90 days. Schedules and reminders get the date they are about. When
unsure, prefer an expiry: `expiring_memories` surfaces lapsing facts so they
can be renewed rather than silently rotting.

**Edit, append, or supersede.**
`edit_memory` when the fact is the same but details changed;
`append_memory` when you learned more about the same fact (it can only extend
a life, never shorten one); when the fact itself changed, `write_memory` the
new one, then `invalidate_memory` the old with `superseded_by` pointing at it;
`invalidate_memory` with a reason when a memory was simply wrong.

**Topics.** Reuse before you create: `suggest_topics(text)` proposes fits for
what you are about to write, `list_topics` shows the list. `create_topic` only
when nothing fits, with a justification that names the near-duplicates and
says what would belong here but not there. Names are general nouns — what the
memories are about — not adjectives or one-off task names. If the list drifts
into fragments, `merge_topics(source, target, reason)` repairs it.

**Search.** One to three distinctive words beat a full sentence. Narrow with
`topics`. `as_of` answers "what did we believe on *\<date\>*". `expand=true`
shows each hit's neighbourhood. `scope="full"` is for when summary-scoped
search found nothing. Search is hybrid keyword + semantic when embeddings are
configured.

## Tools

| tool | what |
|---|---|
| `list_topics(query?)` | the strict topic list with memory and active counts |
| `create_topic(name, description, justification)` | add a topic; rejects near-duplicates unless justified |
| `suggest_topics(text, limit?)` | existing topics that fit a proposed memory; call before `create_topic` |
| `merge_topics(source, target, reason)` | fold one topic into another; revisions recorded, source hidden and redirected to the target |
| `write_memory(summary, body, topics, expires_at?, confidence?, links?)` | create; `links` are `relation:id` strings |
| `read_memory(memory_id, include_history?, as_of?)` | full memory with status, links, optional revision log; `as_of` rewinds it |
| `search_memories(query?, topics?, as_of?, include_expired?, include_invalidated?, scope?, expand?, limit?)` | see below |
| `edit_memory(memory_id, old?, new?, replace_all?, summary?, expires_at?, add_topics?, remove_topics?, note?)` | exact-string body edit and/or metadata change |
| `append_memory(memory_id, text, extend_expiry_to?)` | add to the body; can only lengthen life |
| `invalidate_memory(memory_id, reason, superseded_by?)` | retire; records a `supersedes` link from the successor |
| `link_memories(from_id, to_id, relation)` | `supersedes`, `supports`, `contradicts`, `elaborates`, `depends-on`, `related` |
| `expiring_memories(within?)` | active memories expiring inside the horizon, soonest first |
| `memory_graph(topic?, memory_id?, depth?, include_inactive?)` | graph view as `{nodes, edges, mermaid}` |

`--read-only` registers list_topics, suggest_topics, read_memory, search_memories, expiring_memories, memory_graph.

### Search

`search_memories` is FTS5 + bm25 over **summary and topic names** (body is
weighted zero unless `scope="full"`). Free text is turned into prefix tokens
joined by OR, so a whole question still ranks the best partial matches instead
of matching nothing; `"quoted phrases"` are kept intact.

It is time-aware. Every call has an `as_of` (default now) and returns only
memories that were **valid at that moment**: created before it, not yet expired,
not yet invalidated. Each hit's summary, expiry and status are reconstructed
from the revision log as of that moment (so does `read_memory(as_of=...)`);
ranking itself uses the current text, but topic membership is versioned too:
each hit reports the topics the memory had at that moment.
`include_expired` / `include_invalidated` open the archive.
Each hit reports a `status` (`active`, `expired`, `invalidated`, `superseded`),
its `superseded_by`, and its `link_count`. `expand=true` adds one hop of linked
memories for the top hits, each marked `via`, so a result set reads like a
neighbourhood.

#### Semantic ranking

When an embedder is available, each query is also matched by cosine similarity
against a stored vector per memory (summary, topic names, first 500 chars of
body) and the two rankings are fused with reciprocal rank fusion, so a
paraphrase finds the memory even when no keyword overlaps. Without an embedder,
search is bm25/recency only, exactly as before.

Backends, chosen by `--embed-backend` / `STRICT_MEMORY_EMBED_BACKEND`:

| backend | what | needs |
|---|---|---|
| `local` (default when installed) | `BAAI/bge-small-en-v1.5` on CPU via fastembed (ONNX, no torch); 384 dims, ~130 MB downloaded once to `~/.cache/strict-memory-mcp/fastembed`, a few ms per memory | `pip install 'strict-memory-mcp[local]'` |
| `openai` | any OpenAI-compatible `/v1/embeddings` endpoint | `STRICT_MEMORY_EMBED_API_KEY` (or `OPENAI_API_KEY`), `--embed-url`, `--embed-model` |
| `none` | keyword only | nothing |

`auto` picks `local` if fastembed is importable, else `openai` if a key is set,
else `none`. The model loads lazily on the first write or search, so startup
stays instant. Embedding is best-effort after the write commits and never fails
a write; `--backfill-embeddings` fills in anything missing or embedded with a
different model. Vectors are compared in pure Python, which is fine below tens
of thousands of memories.

### Graph

`memory_graph` returns three shapes, all as node/edge JSON plus a Mermaid
string the client can render:

- no arguments: **topic map**, topics as nodes, edges weighted by how many
  memories share both
- `topic`: that topic's active memories, their typed links (including linked
  memories outside the topic) and the sibling topics each memory is in
- `memory_id` (+ `depth`): breadth-first over typed links, topic nodes attached

### Durability

SQLite in WAL mode with `synchronous=FULL`. Every write is one `BEGIN IMMEDIATE`
transaction that rolls back whole on any failure, and the store serializes all
operations on its single connection with a lock. `memory_revisions` keeps the
summary, body and expiry at every revision (create, edit, append, link,
invalidate). Nothing is unlinked: invalidated memories are frozen (edit/append
refuse) and remain readable by id.

## Running

```bash
uv sync --extra dev
uv run pytest
uv run ruff check src tests

# stdio (default)
uv run strict-memory-mcp --db ~/ATLAS-GROUP/strict-memory-mcp/data/strict-memory.db
# HTTP
uv run strict-memory-mcp --http --host 127.0.0.1 --port 8104
# print the registered tools and exit
uv run strict-memory-mcp --db /tmp/x.db --list-tools
```

Flags and their environment equivalents: `--db` / `STRICT_MEMORY_DB`,
`--read-only` / `STRICT_MEMORY_READ_ONLY`, `--multi-tenant` /
`STRICT_MEMORY_MULTI_TENANT`, `--transport|--stdio|--http` /
`STRICT_MEMORY_TRANSPORT`, `--host`, `--port`.

## Multi-tenancy (ATLAS deployments)

`--multi-tenant` adds a trailing `_atlas_user` parameter to every tool. The
ATLAS backend fills it from the authenticated session and strips anything the
model supplies. Topics **and** memories are namespaced per user; the tenant key
is the identity itself (lower-cased, trimmed, no lossy character mapping), and
a call that arrives without the injection is refused rather than mapped to a
shared tenant.
Without the flag the parameter does not exist in any schema and the server is
single-tenant.

This is namespacing for the trusted-backend case, not authentication: the
server believes whatever `_atlas_user` it is handed, so whoever can speak to
the process directly can name any tenant. That is why `--multi-tenant` is only
accepted with the stdio transport (the CLI refuses it with `--http`): a stdio
server is reachable only by the process that spawned it. Put an authenticating
proxy in front and lift that check if a multi-tenant HTTP deployment is ever
needed.

ATLAS `mcp.json` entry used on the host:

```json
"strict_memory": {
  "command": [
    "/home/garlan/ATLAS-GROUP/strict-memory-mcp/.venv/bin/strict-memory-mcp",
    "--stdio", "--multi-tenant",
    "--db", "/home/garlan/ATLAS-GROUP/strict-memory-mcp/data/strict-memory.db"
  ],
  "cwd": "/home/garlan/ATLAS-GROUP/strict-memory-mcp",
  "transport": "stdio",
  "groups": ["users"]
}
```

## Cold start and import

A fresh tenant has zero topics, so the model's first `write_memory` would fail on the two-topic rule. Two mechanisms fix that:

- **Seed catalog.** On a tenant's first tool call the server silently runs
  `ensure_seeded` (see `src/strict_memory_mcp/seed.py`), which creates any
  missing topic from a curated starter set of 16 (`atlas-platform`,
  `mcp-servers`, `eigenatom`, `subagent-workflows`, `github-and-git`,
  `kubernetes-operations`, `ai-coding-agents`, `personal-people`,
  `user-preferences`, `journal-notes`, `household-groceries`, `side-projects`,
  `cloud-providers`, `access-control`, `data-stores`, `scratch-observations`).
  The names share no hyphen tokens and the descriptions stay lexically apart,
  so they pass the near-duplicate guard; a seed that collides with a topic the
  model already created is skipped, not fatal. It costs one `list_topics` call
  once everything exists. `--seed` runs it from the CLI and prints the count.
- **basic-memory import.** `--import-basic-memory DIR` (or
  `import_basic_memory` in `src/strict_memory_mcp/importer.py`) loads existing
  basic-memory notes (Markdown + YAML front matter, parsed by hand) into the
  store so a tenant starts full instead of empty. Each note keeps its front
  matter `created` (and a past `expires` imports as already-expired), the body
  is preserved under a `<!-- source: basic-memory/<relative path> -->` marker
  line, and topics come from a tag-to-topic map plus the note's folder default.
  The import is idempotent: a note whose source marker is already present is
  skipped. Both flags print their counts as JSON and exit.

```bash
uv run strict-memory-mcp --db /tmp/x.db --tenant garland3@gmail.com --seed
uv run strict-memory-mcp --db /tmp/x.db --tenant garland3@gmail.com --import-basic-memory ~/ATLAS-GROUP/basic-memory/memory/garland3_gmail_com
```

## Design notes

- **Summary-first ranking** is deliberate. The summary is the one field the
  policy forces the model to write carefully, so it is the most reliable signal;
  bodies are noisy and long.
- **Topics are the graph's spine.** Explicit links are opt-in and sparse; topic
  co-membership is dense and free, which is why the topic map and the `expand`
  neighbourhood both lean on it.
- **Expiry never shortens through `append`.** Appending is "I learned more",
  which should not accidentally kill a fact; shortening is an explicit
  `edit_memory(expires_at=...)`.
- **Invalidation is the only removal.** A wrong memory is more useful frozen
  with a reason and a successor than gone.
