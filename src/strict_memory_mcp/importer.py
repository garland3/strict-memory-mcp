"""Import the operator's existing basic-memory notes into this store.

basic-memory keeps Markdown notes with YAML front matter (title, tags, created,
updated, expires) under per-user folders. This importer walks such a tree and
turns every note into a store memory: the first sentence of the body becomes
the summary (or the title, reshaped into a sentence, when it does not
validate), the Markdown body is preserved under a source marker line, topics
come from a hand-built tag map plus the folder default, and creation/expiry
timestamps come from the front matter. Re-running is safe: a note whose
source marker is already present is skipped.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from .seed import ensure_seeded
from .store import Store, StoreError, fmt, utcnow, validate_summary

SOURCE_ROOT = "basic-memory"

# tag -> seed topic name. Covers every tag that occurs twice or more across the
# operator's basic-memory corpus; single-use tags contribute nothing (the
# folder default still applies).
TAG_MAP: dict[str, str | None] = {
    # Atlas family
    "atlas": "atlas-platform",
    "atlas-prod": "atlas-platform",
    "atlas-ui-3": "atlas-platform",
    "atlas-dev": "atlas-platform",
    "atlas prod": "atlas-platform",
    "osii": "atlas-platform",
    "ui": "atlas-platform",
    "gui": "atlas-platform",
    "canvas": "atlas-platform",
    "file-viewer": "atlas-platform",
    "file-browser": "atlas-platform",
    "banner": "atlas-platform",
    "todo": "atlas-platform",
    "memory": "atlas-platform",
    "deployment": "atlas-platform",
    "local": "atlas-platform",
    # MCP family
    "mcp": "mcp-servers",
    "config": "mcp-servers",
    "jira": "mcp-servers",
    "openrouter": "mcp-servers",
    "design": "mcp-servers",
    # Eigen Atom family
    "eigenatom": "eigenatom",
    "business": "eigenatom",
    "embeddings": "eigenatom",
    "fireworks": "eigenatom",
    "rag-endpoint-orchestrator": "eigenatom",
    "multi-tenant": "eigenatom",
    "architecture": "eigenatom",
    "image": "eigenatom",
    "consult": "eigenatom",
    # Subagent orchestration
    "workflow": None,  # on 85 of 118 notes: too generic to carry meaning; the folder and other tags decide
    "subagents": "subagent-workflows",
    "subagent": "subagent-workflows",
    "tmux": "subagent-workflows",
    "monitoring": "subagent-workflows",
    "cleanup": "subagent-workflows",
    # Coding agents
    "claude": "ai-coding-agents",
    "opencode": "ai-coding-agents",
    "agents": "ai-coding-agents",
    "ai": "ai-coding-agents",
    "cli": "ai-coding-agents",
    # Source control
    "github": "github-and-git",
    "git": "github-and-git",
    "gh": "github-and-git",
    "repo": "github-and-git",
    "repos": "github-and-git",
    "org": "github-and-git",
    "pull-requests": "github-and-git",
    "worktree": "github-and-git",
    # Kubernetes and clusters
    "kubernetes": "kubernetes-operations",
    "k3s": "kubernetes-operations",
    "kubectl": "kubernetes-operations",
    "rancher": "kubernetes-operations",
    "ingress": "kubernetes-operations",
    "networking": "kubernetes-operations",
    # People and preferences
    "person": "personal-people",
    "people": "personal-people",
    "user": "personal-people",
    "family": "personal-people",
    "relationship": "personal-people",
    "preference": "user-preferences",
    "prioritization": "user-preferences",
    "journal": "journal-notes",
    "evernote": "journal-notes",
    # Household
    "groceries": "household-groceries",
    "kroger": "household-groceries",
    "reminders": "household-groceries",
    "setup": "household-groceries",
    # Side projects
    "project": "side-projects",
    "fastapi": "side-projects",
    # Cloud vendors
    "digitalocean": "cloud-providers",
    "doctl": "cloud-providers",
    "debugging": "cloud-providers",
    # Access
    "auth": "access-control",
    "oauth": "access-control",
    "security": "access-control",
    # Data stores
    "postgres": "data-stores",
    "duckdb": "data-stores",
    "chat-history": "data-stores",
    # Unsorted
    "reference": "scratch-observations",
}

# Default topic per top-level basic-memory folder. 'projects' is special: its
# default only applies when the note's tags do not already name a topic.
FOLDER_DEFAULTS = {
    "guidelines": "user-preferences",
    "people": "personal-people",
    "projects": "atlas-platform",
    "scratch": "scratch-observations",
    "workflows": "subagent-workflows",
}

NO_EXPIRY = ("", "never", "none", "null")
_LEADING_MD_RE = re.compile(r"^(?:#+\s*|[-*+]\s*|>\s*)+")
_SENTENCE_RE = re.compile(r"^(.*?[.!?])(?:\s|$)", re.DOTALL)


def parse_front_matter(text: str) -> tuple[dict[str, str], list[str], str]:
    """Hand-rolled front matter parse (no PyYAML): returns (fields, tags, body)."""
    lines = text.splitlines()
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines) or lines[i].strip() != "---":
        raise ValueError("note has no '---' YAML front matter block; fix or remove it in basic-memory first")
    fields: dict[str, str] = {}
    tags: list[str] = []
    current: str | None = None
    i += 1
    while i < len(lines) and lines[i].strip() != "---":
        line = lines[i]
        stripped = line.lstrip()
        if stripped.startswith("- ") and current == "tags":
            item = _unquote(stripped[2:])
            if item:
                tags.append(item)
        elif ":" in line:
            key, _, value = line.partition(":")
            key = key.strip().lower()
            current = key or None
            if key == "tags":
                if value.strip():
                    tags = [t.strip() for t in value.strip().strip("[]").split(",") if t.strip()]
            elif key:
                fields[key] = _unquote(value)
        i += 1
    return fields, tags, "\n".join(lines[i + 1 :])


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1].strip()
    return value


def _parse_dt(value: str) -> datetime:
    dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _first_sentence(body: str) -> str:
    text = " ".join(body.split())
    text = _LEADING_MD_RE.sub("", text)
    m = _SENTENCE_RE.match(text)
    return (m.group(1) if m else text).strip()


def _title_sentence(title: str) -> str:
    text = " ".join(title.split())
    text = (text[:1].upper() + text[1:]).rstrip(" .,:;!?")
    if len(text) > 239:
        text = text[:239].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return text + "."


def summary_for(title: str, body: str) -> str:
    """First body sentence when it is a valid summary, else the title as one sentence."""
    try:
        return validate_summary(_first_sentence(body))
    except StoreError:
        return validate_summary(_title_sentence(title))


def topics_for(folder: str, tags: list[str]) -> list[str]:
    """Seed topics for a note: tag map hits plus the folder default, deduped."""
    mapped: list[str] = []
    for tag in tags:
        topic = TAG_MAP.get(tag.strip())  # None = known but deliberately ignored
        if topic and topic not in mapped:
            mapped.append(topic)
    default = FOLDER_DEFAULTS.get(folder, "scratch-observations")
    if folder == "projects":
        # The projects default (atlas-platform) yields to whatever the tags chose.
        if not mapped:
            mapped.append(default)
    elif default not in mapped:
        mapped.append(default)
    if len(mapped) < 2 and "scratch-observations" not in mapped:
        mapped.append("scratch-observations")
    return mapped


def import_basic_memory(store: Store, tenant: str, root: Path, dry_run: bool = False) -> dict:
    """Walk ``root`` for ``**/*.md`` (skipping ``.trash``) and import each note once.

    Returns {imported, skipped, failed: [{path, error}]}. Idempotent: a note is
    skipped when a memory whose body starts with its source marker already
    exists. In dry-run mode nothing is written.
    """
    root = Path(root)
    if not root.is_dir():
        raise StoreError(f"import root {root} is not a directory; pass the basic-memory folder, e.g. .../memory/<user>")
    if not dry_run:
        ensure_seeded(store, tenant)
    imported = skipped = 0
    failed: list[dict[str, str]] = []
    for path in sorted(root.glob("**/*.md")):
        rel = path.relative_to(root).as_posix()
        if ".trash" in path.parts:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            fields, tags, md_body = parse_front_matter(text)
            title = fields.get("title") or path.stem
            marker = f"<!-- source: {SOURCE_ROOT}/{rel} -->"
            if store.has_body_prefix(tenant, marker):
                skipped += 1
                continue
            summary = summary_for(title, md_body)
            created_raw = fields.get("created") or fields.get("updated")
            created_dt = _parse_dt(created_raw) if created_raw else utcnow()
            updated = fields.get("updated") or created_raw or fmt(created_dt)
            expires_raw = fields.get("expires", "")
            expires_at = None if expires_raw.strip().lower() in NO_EXPIRY else expires_raw
            topics = topics_for(rel.split("/")[0], tags)
            clean_body = md_body.strip("\n")
            body = f"{marker}\nTitle: {title}\nUpdated: {updated}\n\n{clean_body}"
            if not dry_run:
                store.write_memory(
                    tenant, summary, body, topics, expires_at=expires_at, confidence="stated", now=created_dt
                )
            imported += 1
        except (StoreError, ValueError, OSError) as exc:
            failed.append({"path": rel, "error": str(exc)})
    return {"imported": imported, "skipped": skipped, "failed": failed}
