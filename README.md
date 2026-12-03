# synapse

Cross-session project memory for [Kiro](https://kiro.dev).

## What it is, and why

Kiro learns a lot about your projects during a session — decisions and their
rationale, tribal procedures, the dangerous zones, how a repo maps to another,
your business glossary, how a past bug was actually resolved. When the session
ends, that knowledge is gone and the next session re-derives it from scratch.

synapse is a small local service that gives Kiro a durable place to **read**
that knowledge at the start of work and **write** to it as it learns, with
minimal supervision. It stores the kind of knowledge that is *not* cheaply
re-derived from the code:

- **decision** — a choice plus its rationale ("we map Postgres to 5433 because…")
- **procedure** — a repeatable how-to ("to run migrations you must…")
- **gotcha** — a dangerous zone / sharp edge ("touching X silently breaks Y")
- **glossary** — a business or domain term and its meaning
- **relation** — a cross-repo relationship ("service-a's events feed service-b")
- **bug_resolution** — a past bug and how it was actually fixed
- **fact** — a durable fact that does not fit the above

Autonomy is kept safe by mechanics rather than by asking permission on every
write:

- **Semantic dedup on write** — adding a note that is a near-duplicate of an
  existing one is rejected (above a cosine-similarity threshold), so the base
  does not fill with restatements.
- **Traceability** — every note carries a type, source, confidence (1-5),
  timestamps and an optional `supersedes` pointer; notes can be linked.
- **Soft-delete** — notes are *deprecated*, never hard-deleted, so history and
  the reason a thing stopped being true are preserved.

### v1 scope

v1 is the **memory / knowledge layer only**. Code indexing, semantic *code*
search, tree-sitter parsing and a Neo4j graph are explicitly **deferred** and
are not part of this release.

## Architecture

- A [typer](https://typer.tiangolo.com) CLI (`synapse …`).
- A local stdio **MCP server** (`synapse serve-mcp`) that Kiro connects to.
- **Postgres + [pgvector](https://github.com/pgvector/pgvector)** for storage
  and cosine similarity search.
- Local embeddings via [fastembed](https://github.com/qdrant/fastembed)
  (`jinaai/jina-embeddings-v2-base-code`, 768-dimensional). No data leaves your
  machine.

## Requirements

- [uv](https://docs.astral.sh/uv/) (manages the Python 3.11+ interpreter and deps)
- Docker + Docker Compose (for the Postgres container)

## Setup

```sh
# 1. Install dependencies into a managed virtualenv
uv sync

# 2. Create your local config (defaults work out of the box)
cp .env.example .env

# 3. Start Postgres + pgvector (maps to host port 5433 to avoid a local 5432)
docker compose up -d

# 4. Initialize the schema (idempotent — safe to re-run)
uv run synapse init-db
```

The first embedding call downloads the fastembed model (~hundreds of MB) into a
local cache; this needs network access once.

## Usage

Every command is run with `uv run synapse …`.

```sh
# Initialize / migrate the schema (idempotent)
uv run synapse init-db

# Add a note (deduped automatically)
uv run synapse add \
  --type decision \
  --title "Synapse Postgres uses host 5433" \
  --content "Host 5432 is taken by another local Postgres, so the container maps to 5433." \
  --repo synapse --tag infra --confidence 4

# Semantic search over active notes (optionally filter by repo / type)
uv run synapse search "why does the db listen on 5433" --repo synapse --limit 5

# Aggregate counts of the knowledge base
uv run synapse stats

# Export everything to JSON (stdout, or a file with --out)
uv run synapse export --out synapse-backup.json

# Import from a JSON export (see "Import" note below)
uv run synapse import synapse-backup.json

# Run the MCP stdio server (normally launched by Kiro, not by hand)
uv run synapse serve-mcp
```

Run `uv run synapse --help` (or `uv run synapse <command> --help`) for the full
list of options.

## How Kiro uses it

Kiro talks to synapse through the MCP server (`synapse serve-mcp`), which
exposes these tools (all confined to the process's spaces, see "Spaces"):

| Tool | Purpose |
| --- | --- |
| `memory_search` | Semantic search over active notes (compact, size-capped). |
| `memory_get_context` | Load the active knowledge for one repo. |
| `memory_get` | The full content of a few notes by id (expands compact results). |
| `memory_add` | Store a durable, non-trivial piece of knowledge (deduped). Cited files are indexed on the spot. |
| `memory_update` | Refine an existing note (re-embeds when text changes). |
| `memory_link` | Create a directed relation between two notes. |
| `memory_deprecate` | Soft-delete a note (optionally superseded by another). |
| `memory_verify` | Re-read a note's source files now and mark it verified. |
| `memory_locate` | Find indexed files by path. |
| `memory_index` | Index (incrementally) the files of the process's own spaces. |
| `memory_stats` | Aggregate counts for a quick health overview. |
| `memory_search_all` | Read-only search across every space; exists only with `SYNAPSE_CROSS_SPACE=on`. |

**What gets indexed**: files with a code or doc extension, up to `SYNAPSE_INDEX_MAX_FILE_BYTES`, outside the
always-skipped directories (`.git`, `node_modules`, `.venv`, `build`, `target`…). The root's `.gitignore` applies,
and so does each repo's own `.gitignore` (directly under the root). Linked git worktrees (`git worktree add`: a
`.git` file pointing into `.git/worktrees/`) are skipped as copies of another repo; submodules are kept. A file a
note cites is indexed when the note is added, updated or verified, so freshness works without a full
`index-repos`. `memory_index` (MCP) and `synapse index-repos` (CLI) index the whole space; both are incremental.

To wire it into Kiro, register the server in your workspace's
`.kiro/settings/mcp.json` with `command: "uv"` and
`args: ["run", "--directory", "<path-to>/synapse", "synapse", "serve-mcp"]`,
and pass the `SYNAPSE_DB_*` and `SYNAPSE_EMBEDDING_MODEL` env vars.

A companion steering file (`.kiro/steering/synapse-memory.md`, `inclusion:
always`) tells Kiro to query `memory_get_context` / `memory_search` *before*
exploring a repo from scratch, and to call `memory_add` whenever it learns a
durable, non-trivial fact. The read-only tools (`memory_search`,
`memory_get_context`, `memory_stats`) are safe to auto-approve.

## Run it as a daemon (shared by Kiro and other MCP clients)

Over stdio every client starts its own server and loads the embedding model each time. As a daemon, one process
serves all of them over local HTTP. The same commands work on Linux, macOS and Windows:

```bash
docker compose up -d                  # the database (restarts by itself: restart: unless-stopped)
uv tool install git+https://github.com/DevprojectEkla/synapse
synapse init-db                       # new database only: creates the schema
synapse install-service --directory <folder holding your .env>
synapse uninstall-service             # stops the daemon and removes its definition (the database is left alone)
```

`install-service` writes a user-level definition (no admin rights), registers it and starts it at every login:

| OS | Service | Definition | Log |
| --- | --- | --- | --- |
| Linux | systemd user unit `synapse-mcp.service` | `~/.config/systemd/user/` | `journalctl --user -u synapse-mcp` |
| macOS | launchd LaunchAgent `com.devprojectekla.synapse-mcp` | `~/Library/LaunchAgents/` | `~/Library/Logs/synapse-mcp.log` |
| Windows | Task Scheduler task `Synapse MCP` (at logon, `pythonw`, no console window) | `%LOCALAPPDATA%\synapse\` | `%LOCALAPPDATA%\synapse\synapse-mcp.log` |

Clients then connect to `http://127.0.0.1:8765/mcp` (streamable HTTP; `--port` to change it). `--directory` is where
`.env` is read from (the service and `synapse serve-mcp --directory` both honour it, on every OS). `--no-start` only
writes the definition and prints the command that registers it. `synapse serve-mcp --transport http` runs the same
server in the foreground; `--log-file` sends its output to a file. stdio remains the default, so existing Kiro setups
keep working.

There is **no authentication**: the server only listens on loopback, and refuses any other address unless
`--allow-remote` is passed explicitly. Any process of your user session can reach it.

## Spaces: one database, separated knowledge

Every note belongs to a **space**: the root directory it was written from (`SYNAPSE_REPO_ROOTS`), for example
`~/work` or `~/perso`. A synapse process only sees and writes the notes of its roots' spaces. The confinement is
applied in SQL by synapse itself, so it does not depend on how the client's agent behaves:

- search, context, `memory_get`, stats and `locate` only return what belongs to the process's spaces;
- a note of another space cannot be updated, linked, deprecated or verified. Synapse answers "not found", exactly as
  for an id that does not exist, so it never reveals that the note exists;
- near-duplicates are only checked within the note's own space;
- the freshness of a note is computed from the files indexed under its own space. A repo with the same name in
  another space is a different repo.

A root inside a known space (a workspace opened on one repo, `~/perso/app`) gives that space, restricted to the
notes tagged with the repo (`app`). New notes written from it go to the space and carry the repo. A process
without any root (a bare CLI) is **unscoped**: it sees every note, and its new notes are *unassigned*.

```bash
synapse spaces                                # every space and its note counts ('(unassigned)' = no space yet)
synapse assign-space ~/work                   # move the unassigned notes (from before spaces) into a space
synapse assign-space ~/perso --repo app       # ... or only those tagged with a repo
```

Unassigned notes are visible to no space until they are assigned. After upgrading, run `synapse init-db` (it adds
the column) and then `assign-space`.

**Shared spaces, read only.** `SYNAPSE_READ_SPACES` lists other spaces this process may *read* in addition to its
own (same forms as `SYNAPSE_REPO_ROOTS`), for example a space of conventions shared by every project. Their notes
appear in search, context, `memory_get` and stats with their `space`. They cannot be updated, linked, deprecated or
verified from here: synapse says the note is read only. New notes always go to the process's own space. A space
that is not listed stays invisible, so reading `shared` from `work` does not open `perso`.

**Searching beyond the space** is a separate tool, `memory_search_all`. It is read only, and each result carries
the `space` it comes from. The tool **only exists** when the server is started with `SYNAPSE_CROSS_SPACE=on`: a
client that does not opt in cannot reach another space, even if its agent tries. A client that opts in can still
ask for your confirmation on each call (in a client with a per-tool approval list, add it there; for Kiro, leave it out of `autoApprove`).

## Import recomputes embeddings

`synapse import` does **not** trust any stored vectors. It recomputes each
note's embedding from its title and content on insert. This keeps imports
correct across embedding-model or dimension changes; the export JSON documents
this with `"embeddings": "recomputed-on-import"`. The trade-off is that import
needs the embedding model available (network for the first download).

## Configuration

All settings are environment variables prefixed `SYNAPSE_` (see `.env.example`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `SYNAPSE_DB_HOST` | `localhost` | Postgres host |
| `SYNAPSE_DB_PORT` | `5433` | Postgres port (container maps 5432 → 5433) |
| `SYNAPSE_DB_NAME` | `synapse` | Database name |
| `SYNAPSE_DB_USER` | `synapse` | Database user |
| `SYNAPSE_DB_PASSWORD` | `synapse` | Database password |
| `SYNAPSE_EMBEDDING_MODEL` | `jinaai/jina-embeddings-v2-base-code` | fastembed model (768-dim) |
| `SYNAPSE_SIMILARITY_THRESHOLD` | `0.90` | Cosine similarity at/above which a new note is treated as a near-duplicate |
| `SYNAPSE_REPO_ROOTS` | none | Roots (parents of repos): the file index, and the **spaces** this process may see (see "Spaces") |
| `SYNAPSE_CROSS_SPACE` | `off` | `on` offers `memory_search_all`, a read-only search across every space |
| `SYNAPSE_READ_SPACES` | none | Other spaces read (never written) in addition to the roots' own |
