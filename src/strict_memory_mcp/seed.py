"""Cold-start catalog: a curated starter topic set for a fresh tenant.

A brand new tenant has zero topics, so the model's very first write_memory
fails on the "needs at least two topics" rule. ``ensure_seeded`` creates a
small, deliberately general topic set on a tenant's first use so the first
call succeeds; it is cheap when the catalog already exists (one list_topics
call, nothing written).

Names are chosen so that no two seed topics share a hyphen token and the
descriptions stay lexically apart, which lets them pass the near-duplicate
guard in :meth:`Store.create_topic` without special pleading.
"""

from __future__ import annotations

from .store import Store, StoreError

# (name, description, justification) — justification starts with "seed catalog:"
# and states what belongs here and, where a neighbour exists, what stays there.
SEED_TOPICS: list[tuple[str, str, str]] = [
    (
        "atlas-platform",
        "The Atlas app end to end: atlas-ui-3 code, atlas-dev and atlas-prod environments, launches, "
        "config behaviour, UI features and the release flow.",
        "seed catalog: everything about the Atlas application itself, its environments and its UI; "
        "distinct from 'mcp-servers', which is about MCP integrations, and from 'kubernetes-operations', "
        "which is about cluster administration rather than the app.",
    ),
    (
        "mcp-servers",
        "MCP integrations in use or planned: which servers exist, how each one is configured, authed and "
        "wired into clients.",
        "seed catalog: the MCP server surface itself (selection, config, transports); the Atlas app that "
        "hosts them lives in 'atlas-platform', so integration notes belong here instead.",
    ),
    (
        "eigenatom",
        "The Eigen Atom venture with Adam Hooker: RAG systems, embedding providers, consulting engagements "
        "and company strategy.",
        "seed catalog: the Eigen Atom business and its technical work; 'atlas-platform' is the separate "
        "Atlas application and 'side-projects' is for other self-started builds, so neither fits.",
    ),
    (
        "subagent-workflows",
        "Launching, supervising and cleaning up subagents: tmux windows, launch prompts, stuck detection, "
        "result retention and collision handling.",
        "seed catalog: the mechanics of running subagents; 'ai-coding-agents' covers the coding CLIs "
        "themselves (Claude, OpenCode, model routing), while this topic is about orchestrating agent runs.",
    ),
    (
        "github-and-git",
        "Source control practice: branches, worktrees, pull requests, review flow, org and repo management, "
        "merge conflicts and pushing to the right remote.",
        "seed catalog: git and GitHub mechanics; 'atlas-platform' records the Atlas app, so PR and repo "
        "hygiene belongs here regardless of which project it serves.",
    ),
    (
        "kubernetes-operations",
        "Cluster administration: k3s and Rancher setup, kubeconfig quirks, kubectl access, ingress routes, "
        "running workloads and node health.",
        "seed catalog: operating clusters day to day; 'cloud-providers' covers the vendor accounts and "
        "billing behind them, while this topic is the operational work inside the cluster.",
    ),
    (
        "ai-coding-agents",
        "Running AI coding agents day to day: Claude, OpenCode and other CLIs, their configuration, model "
        "routing through OpenRouter and agent skills.",
        "seed catalog: the agent tools and their setup; 'subagent-workflows' is about how launched "
        "subagents are supervised and cleaned up, so CLI configuration and skills belong here.",
    ),
    (
        "personal-people",
        "People in the life of the user: family, friends, colleagues and business contacts, plus context on "
        "each relationship.",
        "seed catalog: facts about specific humans and relationships; 'user-preferences' records standing "
        "instructions instead of people, and 'eigenatom' contacts only when the venture context dominates.",
    ),
    (
        "user-preferences",
        "Standing instructions and taste: how journal entries get handled, filing rules, prioritisation "
        "instincts and durable working style.",
        "seed catalog: how the user wants things done, as opposed to 'personal-people', which is about "
        "people; 'journal-notes' holds the journaling destination itself.",
    ),
    (
        "journal-notes",
        "Journaling destination and habits: the Evernote Journal notebook, what belongs in daily entries and "
        "how notes move there.",
        "seed catalog: where journal notes live and how they flow; 'user-preferences' is the broader "
        "standing-instruction bucket, so the Evernote notebook specifics sit here.",
    ),
    (
        "household-groceries",
        "Home logistics: grocery runs, the Kroger cart automation, reminder scripts and anything else that "
        "keeps the household supplied.",
        "seed catalog: domestic errands and automations; 'side-projects' is for software built for its own "
        "sake, while this topic tracks shopping and home routine.",
    ),
    (
        "side-projects",
        "Self-started builds outside work: the agent manager service, Garland Industries website, "
        "atlas-watcher and other personal software.",
        "seed catalog: personal software projects that are neither the Atlas app ('atlas-platform') nor the "
        "Eigen Atom venture ('eigenatom').",
    ),
    (
        "cloud-providers",
        "Hosted infrastructure vendors: DigitalOcean droplets, doctl, Fly.io and similar accounts, billing "
        "and region choices.",
        "seed catalog: the vendor layer under everything; 'kubernetes-operations' is the work inside "
        "clusters, while droplets, accounts and CLI access to vendors belong here.",
    ),
    (
        "access-control",
        "Who can sign in where: OAuth choices, static group membership, admin gates, Cloudflare fronts and "
        "least privilege.",
        "seed catalog: authentication and authorisation decisions across systems; 'mcp-servers' records "
        "which integrations exist, while this topic records who may reach them.",
    ),
    (
        "data-stores",
        "Databases and persistence: Postgres instances, DuckDB files, chat history storage and schema "
        "decisions for apps.",
        "seed catalog: where data lives and how it is shaped; 'atlas-platform' covers the app's features, "
        "while storage engines and schemas belong here.",
    ),
    (
        "scratch-observations",
        "Raw captures not yet filed anywhere: open questions, quick findings, session snapshots and material "
        "awaiting a proper home.",
        "seed catalog: the quarantine shelf for unsorted observations; every other seed topic has a "
        "definition, so anything that fits none of them lands here.",
    ),
]


def ensure_seeded(store: Store, tenant: str) -> int:
    """Create any missing seed topic for ``tenant``; return how many were created.

    Cheap when the catalog already exists: one ``list_topics`` call and no writes.
    A seed topic that collides with a topic the model already created is skipped
    rather than fatal — the tenant evidently has something covering it.
    """
    existing = {t["name"] for t in store.list_topics(tenant)}
    created = 0
    for name, description, justification in SEED_TOPICS:
        if name in existing:
            continue
        try:
            store.create_topic(tenant, name, description, justification)
            created += 1
        except StoreError:
            continue
    return created
