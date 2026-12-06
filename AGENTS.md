# DOX framework — hpm (Hybrid Persistent Memory)

DOX is a performant AGENTS.md hierarchy. This file is the root contract for the
hpm repository. Every AGENTS.md in the tree is a binding work contract for its
subtree.

## Core Contract

- AGENTS.md files are binding work contracts for their subtrees
- Work products, source materials, instructions, records, assets, and durable
  docs must stay understandable from the nearest applicable AGENTS.md plus every
  parent AGENTS.md above it

## Read Before Editing

1. Read AGENTS.md files from root to target path before editing
2. Use the nearest AGENTS.md as the local contract
3. If docs conflict, the closer doc controls

## Purpose

A shared, single-user, local memory system for AI agents.
Provides automatic capture of conversation turns, immediate local embedding,
hybrid semantic + keyword recall, and cited-answer retrieval — all running
entirely on-device with sqlite-vec.

## Ownership

| Area | Owner |
|------|-------|
| CLI tool (`hpm`) | `src/hpm/` |
| Hermes auto-capture sidecar | `src/hpm/sidecar.py` |
| Pi extension plan | `planned/PI_EXTENSION.md` |
| Dashboard | `src/hpm/dashboard.py` |
| Decay evaluator | `src/hpm/decay.py` |
| Wiki layer | `src/hpm/wiki/` |
| Conflict detector | `src/hpm/conflict.py` |
| Deferred optimizations | `planned/DEFERRED_OPTIMIZATIONS.md` |

## Local Contracts

### Architecture (immutable)

1. **Three memory jobs** — Storage, Injection, Recall. Each job is a separate concern.
2. **Multi-tier recall** — Tier 0 (injected context) → Tier 1 (hybrid vector + BM25 search) → Tier 2 (cross-encoder reranker) → Tier 3 (cited-answer synthesis via LLM).
3. **Immediate embedding** — Every captured turn is vector-embedded immediately (~20ms with BGE-small). No batch deferral. Memories must be queryable within seconds of capture.
4. **Shared CLI bridge** — Both Hermes and Pi communicate with the vector store through the `hpm` CLI. No agent-specific code in the storage layer.
5. **sqite-vec with WAL mode** — `PRAGMA journal_mode=WAL;`, `PRAGMA synchronous=NORMAL;` (applied only when the connection actually reached WAL), `PRAGMA busy_timeout=1000;`, write retry with exponential backoff (5 attempts, 100ms base, up to 800ms) keyed on SQLite's `SQLITE_BUSY`/`SQLITE_LOCKED` error code (`database is locked` / `database table is locked` wording only as fallback). Every capture, conflict, decay and query-reinforcement write runs as one `BEGIN IMMEDIATE` … commit that is retried as a unit, and the helper refuses a connection that already has a transaction open or a `work()` that commits behind its back — so a failed write never leaves a `memories` row without its `memories_vec` row. A merge refreshes `last_accessed` with `decay_score`, or the next decay pass would evict the row as stale. WAL+NORMAL means an OS crash or power loss loses commits since the last checkpoint, not the database; the daily log is a best-effort backup, not fsynced. Required from day one for concurrent access (Hermes sidecar, Pi extension, cron evaluator).
6. **Local embeddings** — BGE-small-en-v1.5 (384d) via fastembed (ONNX). On-device CPU, zero API cost, ~3ms per embedding.
7. **Cross-encoder reranker** — `cross-encoder/ms-marco-MiniLM-L-6-v2` for Tier 2. Loaded transiently on query (~200 MB spike, unloads after). Requires `sentence-transformers` (optional extra: `pip install -e '.[reranker]'` — this project is installed from a checkout; the PyPI name `hpm` is an unrelated package, so never document `pip install hpm[...]`). Reranking is never a prerequisite: if the module is missing or broken, or the model cannot be loaded or scored, Tier 2 returns the raw Tier 1 hybrid order (`keep` still honoured, no `rerank_score` added) and logs one warning per reason — recall must never fail on a reranker problem. A missing or broken module disables Tier 2 for the rest of the process (an install needs a restart). Load and scoring failures pause it for `RERANK_RETRY_SECONDS` (60s) and are retried after that, unload the model first, and never retry per request — a doomed download would stall the single-threaded MCP dispatcher. Warning text goes through `_describe()`, which redacts `user:pass@` and query strings out of third-party exception text.
8. **Summarization via configured LLM provider** — Set by `HPM_LLM_PROVIDER` env var. Supports Z.AI/GLM, OpenCode Go, Anthropic, OpenAI, and OpenRouter. No hardcoded endpoints.
9. **Daily log as audit trail** — Captures also append to `~/.hpm/daily/YYYY-MM-DD.md` as a plain-text backup, but the vector store is the primary recall source. `HPM_DAILY_LOG` is read at call time (`daily._resolve_log_dir`); when it is unset the canonical `config.DAILY_LOG_DIR` applies. The append is best-effort: any trail-path, encoding or filesystem failure logs one warning per distinct cause (the same cause stays silent, the next success clears it), returns `None`, and never fails a capture whose memory is already committed — the sidecar must advance its cursor rather than re-summarize the turn. Unencodable characters are replaced (`encode("utf-8", "replace")`) so the line still lands, and an entry left mid-line by an earlier failed write gets a newline before the next one. The trail directory this code creates is `0700` (missing ancestors keep the default mode) and new day files are `0600`, opened with `O_NOFOLLOW`; existing files keep their mode and content.
10. **Structured answer with citations** — Recall returns a written answer citing specific source files and timestamps. If nothing relevant is found, says so explicitly (GBrain pattern).
11. **Prefix-safe sidecar cursor with rate-limited retries** — The sidecar's per-session cursor advances past every turn that was captured (or deliberately skipped as too short) and stops in front of the first turn that failed, so a failed capture is retried alone: earlier turns are never re-summarized and later turns wait instead of being captured twice. Messages are read and the cursor keyed by message id, so a clock step cannot reorder a turn or leave an id behind the watermark uncaptured. `capture_turn_to_memory` returns `None` only for a skip and raises on failure — the cursor rule keys on that — and a turn longer than `TURN_MAX_CHARS` is truncated head-and-tail before summarization rather than re-sent verbatim until the provider rejects it. Consecutive failures back off per session from 60s to 1800s in the poll loop's memory, so an expired key costs one request per window instead of one per poll; each attempt warns with the redacted cause (`rerank._describe`), the session, the held cursor position and the retry delay, and the recovery warns once. There is no attempt cap and no dead-letter: a turn the provider rejects on its own content parks that session's capture at one attempt per window until it is accepted. The budget is per-process, so a restart retries immediately, and nothing outside the sidecar log shows a parked session — `hpm status` reports store statistics only. Delivery is at-least-once across a hard crash: the memory is committed before the cursor is saved, so a kill in that window re-summarizes the turn (dedup absorbs the row, the trail line repeats); the cursor file is replaced atomically so a torn write cannot move it backwards.

### Data model

| Field | Type | Description |
|-------|------|-------------|
| `id` | `text` | UUID v4 |
| `content` | `text` | Summarized memory entry (2-4 bullets) |
| `embedding` | `vector(384)` | BGE-small embedding |
| `source` | `text` | JSON array of sources, e.g. `["hermes"]` or `["hermes","pi"]` |
| `session_id` | `text` | Source session ID |
| `timestamp` | `datetime` | When captured |
| `tags` | `text[]` | Auto-tagged: project, topic, client |
| `decay_score` | `float` | 0.0–1.0, computed by cron evaluator |

### Build & run

```bash
# CLI entry point
hpm setup
hpm capture <text> [--tags ...] [--session-id] [--no-summarize]
hpm query "<query>" [--limit N] [--tags ...] [--mode vector|keyword|hybrid]
hpm save "<fact>" [--tags ...]
hpm answer "<query>" [--limit N] [--no-rerank]
hpm sidecar [--once] [--poll-interval N]
hpm status
hpm decay --run [--spot-check]
hpm conflict --run [--max-pairs N]
hpm dashboard [-o PATH]
hpm wiki init
hpm wiki compile <topic> [--force]
hpm wiki find <query>
hpm wiki sync [--hours N] [--dry-run]
hpm wiki lint [--fix]
hpm wiki git <args>          # e.g. status, log, push, pull, remote add

# MCP server registration
hermes mcp add hpm --command python3 --args /path/to/hpm_mcp_server.py
```

### Environment variables

| Variable | Required | Description |
|----------|----------|-------------|
| `HPM_LLM_PROVIDER` | No | `zai` (default), `opencode`, `anthropic`, `openai`, `openrouter` |
| `GLM_API_KEY` | For zai | API key for Z.AI / GLM (auto-loaded from `~/.hermes/.env` when present) |
| `GLM_BASE_URL` | No | Defaults to `https://api.z.ai/api/coding/paas/v4` |
| `OPENCODE_GO_API_KEY` | For opencode | API key for OpenCode Go |
| `OPENCODE_GO_BASE_URL` | No | Defaults to `https://opencode.ai/zen/go/v1` |
| `ANTHROPIC_API_KEY` | For anthropic | API key for Anthropic |
| `ANTHROPIC_BASE_URL` | No | Defaults to `https://api.anthropic.com/v1` |
| `OPENAI_API_KEY` | For openai | API key for OpenAI |
| `OPENAI_BASE_URL` | No | Defaults to `https://api.openai.com/v1` |
| `OPENROUTER_API_KEY` | For openrouter | API key for OpenRouter |
| `OPENROUTER_BASE_URL` | No | Defaults to `https://openrouter.ai/api/v1` |
| `HPM_LLM_MODEL` | No | Model override (defaults per provider) |
| `HPM_ANSWER_MODEL` | No | Separate model for cited-answer synthesis |
| `HPM_EMBEDDING_MODEL` | No | Defaults to `BAAI/bge-small-en-v1.5` |
| `HPM_EMBEDDING_DIM` | No | Defaults to `384` |
| `HPM_DB_PATH` | No | Defaults to `~/.hpm/memories.db` |
| `HPM_DAILY_LOG` | No | Defaults to `~/.hpm/daily/` |

### Key design decisions (do not change without review)

- **sqlite-vec over pgvector** — Single-user local only. No PostgreSQL, no RLS, no network.
- **Every-turn capture** — After each conversation turn, not end-of-session. Prevents memory gaps.
- **Summarization before embedding** — Raw transcripts are too bulky. Condense first, then embed.
- **Daily log as secondary** — The markdown daily log is a text backup, not the recall source. Do not revert to batch-embedding from daily logs (deepseek-v4-pro identified this as a critical flaw).
- **Hermes sidecar watches state.db** — No official post-turn hook in Hermes plugin API. Sidecar polls `~/.hermes/state.db` SQLite session store. This is an acknowledged design constraint.
- **Pi auto-capture depends on extension API** — If Pi lacks a post-turn hook, fall back to polling its session file. Confirm API surface during Phase 3.

## Work Guidance

Before any code editing in this repository, load the `code-workflow` skill and follow its instructions. This skill defines the standard engineering workflow: branching conventions, pre-edit ritual, TDD (via `tdd` skill), conventional commits, quality gates, PR creation, and documentation updates.

### Build order

Phases 1, 2, 4, and 5 are complete. Phase 3 (Pi Extension) remains.
Phase 6 is proposed — see `planned/DEFERRED_OPTIMIZATIONS.md#phase-6-proposed-agent-usage-validation--observability`.

1. **Phase 1** — Foundation: sqlite-vec + hpm CLI (capture, query, save) + Hermes sidecar
2. **Phase 2** — Hermes Enhancement: reranker + cited answers + `/memory-find`
3. **Phase 3** — Pi Extension: TypeScript extension *(not started)*
4. **Phase 4** — Cross-Agent Coherence: dedup + conflict detector *(complete)*
5. **Phase 5** — Observability: decay evaluator + dashboard + cron
6. **Phase 6 (proposed)** — Agent usage validation & observability *(evaluate items V1–V6 in planned/DEFERRED_OPTIMIZATIONS.md)*

### Per-commit workflow (Ryan's convention)

- One logical change per git commit
- Each commit validated (type-check / build / test) before the next starts
- Destructive operations (rm, delete) reviewed before execution

### Testing

- The suite must never write into the live store. `tests/conftest.py` points `HPM_DAILY_LOG`, `HPM_DB_PATH`, `config.WIKI_DIR` and the sidecar's cursor/state paths at each test's `tmp_path`; `tests/test_isolation.py` pins that for every writer (MCP handlers, CLI, sidecar). A test line in the daily trail is indistinguishable from a real capture (contract #9), so a writer that resolves its own data path is a test bug, not a fixture inconvenience.
- `HPM_DAILY_LOG` and `HPM_DB_PATH` are honoured at call time, so the fixtures work by environment, not by patching module constants. Constants bound at import (`sidecar.CURSOR_FILE`, `sidecar.STATE_DB`, `config.WIKI_DIR`) are patched explicitly.
- No test may resolve a real LLM provider, and no handler test may load the embedding model: fastembed caches into `/tmp/fastembed_cache` and fetches from HuggingFace on a cold machine, so a real `embed_text` is both slow and an outbound request. The summarizer is stubbed at the seam the handler calls (`hpm_mcp_server.summarize.summarize_turn`) with `hpm.summarize.llm.complete` pinned to raise, which makes a stub that stops aiming fail loudly instead of dialing out from a machine that exports a key.
- Verify the rule with `GLM_API_KEY= OPENAI_API_KEY= ANTHROPIC_API_KEY= OPENROUTER_API_KEY= OPENCODE_GO_API_KEY= python -m pytest tests/ -q`. Keys are emptied rather than unset (`env -u`), because `config._load_dotenv` repopulates any key already present in `~/.hpm/.env` or `~/.hermes/.env`, so an unset window proves nothing; an empty value is set, so the loader leaves it alone. `python -m pytest` rather than the `pytest` console script, because root-level `hpm_mcp_server.py` is only importable with the working directory on `sys.path`.

### Verification

Before each commit:
- [ ] Python code is syntactically valid (`python3 -c "import ast; ast.parse(open(f).read())"`)
- [ ] sqlite-vec schema is compatible with the data model in this AGENTS.md
- [ ] If changing the CLI interface, update both this AGENTS.md and the design doc
- [ ] If changing the embedding or reranker model, update the RAM footprint analysis

## Closeout

1. Update nearest owning AGENTS.md if the change affects purpose, structure, contracts, or workflows
2. Remove stale or contradictory text
3. Run existing verification when relevant

## Child DOX Index

_No child AGENTS.md files exist yet. Created as the project grows (likely `src/hpm/AGENTS.md` once that directory needs its own contracts).

## User Preferences

- **One logical change per git commit**, each validated before the next starts
- **Destructive ops require review** — confirm before rm/delete/drop operations
- **Chunked plans with verification** between each chunk
- **Concise terminal-friendly responses** — plain text, not markdown, for delivery
- **Styled HTML for plans/docs** — dual human+agent readability with embedded CSS and JSON metadata block
- **Multi-provider LLM support** — all LLM calls (summarization, spot-checks, cited-answer synthesis) go through the configured provider set by `HPM_LLM_PROVIDER`
- **Single-user local only** — no PostgreSQL, no team sharing, no RLS
