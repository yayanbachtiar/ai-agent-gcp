# ai-agent-gcp — Safety-First Slack DevOps & SRE Copilot

An open-source AI DevOps & SRE assistant for **Slack**, **Telegram**, and **HTTP API** built for **Google Cloud Platform** workloads (Cloud Run, Cloud SQL, Cloud Monitoring, Cloud Logging, Cloud Build, BigQuery Billing, and Compute Engine).

📖 **Documentation:** [https://yayanbachtiar.github.io/ai-agent-gcp](https://yayanbachtiar.github.io/ai-agent-gcp)

> **Core Safety Principle:** Approval is enforced in **code**, not in the prompt. The LLM never receives an execute tool — it can only *propose* infrastructure changes (rollback, scale, restart, deploy, learned KB writes), which remain blocked until a designated human approver clicks **Approve** on an HMAC-signed Slack card.

---

## Architecture

```text
Slack (Client Channel vs Internal DevOps Channel) / Alert Webhooks
                           │
                           ▼
        FastAPI Webhook / Slack Bolt (app.py / server.py)
                           │
      ┌────────────────────┼────────────────────┐
      ▼                    ▼                    ▼
Intent Router        Guardrails & Policy   Thread Memory
& Channel Guard      (Code-Enforced Gate)  & Second Brain
      │                    │                    │
      ▼                    ▼                    ▼
┌─────────────────┐  ┌──────────────────┐  ┌─────────────────────────┐
│ READ-ONLY TOOLS │  │ MULTI-AGENT / LANGGRAPH│ │ APPROVAL-GATED ACTIONS │
│ (No Approval)   │  │ RCA (worker.py)          │ │ (Propose Only -> HITL) │
├─────────────────┤  ├──────────────────────────┤ ├────────────────────────┤
│ get_gcp_metrics │  │ LangGraph StateGraph     │ │ propose_rollback (Run) │
│ check_infra     │  │   (triage -> parallel    │ │ propose_scale (Run)    │
│ list_revisions  │  │    fan-out -> RCA)       │ │ propose_restart (Run)  │
│ get_ci_status   │  │ OR CrewAI OpsIncidentCrew│ │ propose_deploy (Build) │
│ answer_from_docs│  │ Log + DB + KB + History  │ │ propose_add_kb         │
│ healthcheck     │  └──────────────────────────┘ │ create_github_issue    │
└─────────────────┘                               └───────────┬────────────┘
└─────────────────┘                                    │ Human taps Approve
                                                       ▼
                                          execute_action() — verifies
                                          HMAC token + approved record
                                          + per-service policy bounds
```

---

## Key Features

### 1. Code-Enforced Human-in-the-Loop (HITL) Safety
- **No direct execution by LLM**: `execute_action` is explicitly in `FORBIDDEN_TOOLS`.
- **HMAC-signed Slack buttons** (`agent/tokens.py`): prevents forged or expired approval payloads.
- **Per-service policies & scaling guardrails** (`policies.yaml`): restrict which actions (`restart`, `rollback`, `scale`, `deploy`) and `min_instances` / `max_instances` bounds are allowed per service.
- **Channel separation**: internal DevOps tools are automatically blocked in client-facing channels when `DEVOPS_CHANNEL_ID` is set.
- **Full audit trail**: every tool call, proposal, approval, denial, and execution is logged to JSONL, Slack `#audit`, and optionally Firestore.

### 2. Read-Only DevOps, FinOps & SRE Visibility
- **4 Golden Signals + BigQuery FinOps** (`get_gcp_metrics`, `get_finops_summary`): queries GCP Cloud Monitoring for Cloud Run p50/p95/p99 latency, HTTP 5xx, CPU/Memory, Cloud SQL, and Compute Engine VM CPU, plus BigQuery Billing Export with `maximumBytesBilled` guardrails and Waste Advisor recommendations.
- **0-Token Deterministic Slash Commands** (`agent/slash_commands.py`): `/ops billing`, `/ops metrics`, `/ops infra`, and `/ops finops` bypass the LLM completely with instant ack and async Slack Block Kit delivery.
- **Database & Redis Diagnostics** (`check_infra_health`, `list_db_tables`, `describe_db_table`, `query_readonly_sql`): read-only `SELECT`-only SQL inspection with mandatory `LIMIT` and automatic PII column redaction, plus Redis memory/client/queue checks.
- **CI/CD & Revision Inspection** (`get_ci_status`, `list_cloud_run_revisions`): recent Cloud Build runs, GitHub commits & Actions, active Cloud Run revisions, and traffic splits.
- **Hybrid BM25 + Gemini RAG & Self-Learning KB** (`answer_from_docs`, `agent/learned_kb.py`): combines stdlib BM25 with `gemini-embedding-001` vectors and permanent approval-gated KB entries (`/ops learn` or `propose_add_kb`).

### 3. Proactive Incident Response, Deploy Routing & Multi-Engine RCA
- **Inbound Error Router** (`agent/log_router.py`): accepts app webhooks, GCP Cloud Logging Pub/Sub, and Cloud Monitoring alerts with Redis storm deduplication.
- **Deploy Notification Router** (`agent/deploy_router.py`, `POST /webhooks/deploy-notify`): parses Git commit trailers (`Slack-Thread:`, `Slack-Mention:`, `Client-Note:`) to post rich deploy cards to ops channels and safe updates to client threads.
- **Dual RCA Engines — LangGraph & CrewAI** (`OPS_ENGINE=graph|crew`):
  - **LangGraph StateGraph** (`agent/graph.py`, `OpsIncidentGraph`): deterministic stateful graph (`triage ──▶ gather_evidence [parallel: gcp_logs, db_findings, kb_docs, incident_history] ──▶ synthesize_rca`) with per-node checkpointing (Redis or in-memory), single schema-validated `OpsAdvisorySchema` synthesis, and `langgraph.graph.StateGraph` support (with zero-dependency fallback).
  - **CrewAI** (`agent/crew/`, `OpsIncidentCrew`): read-only multi-agent RCA crew (`Log Investigator`, `DB Analyst`, `Code Advisor`, `Incident Summary`).
- **Daily Executive & Golden Signals Digest** (`agent/digest.py`): posts service health, incident counts, AI token spend, and GCP Golden Signals + billable time summary.

### 4. RBAC, HTTP Chat API, MCP & Self-Engineering
- **Actor RBAC & HS256 JWT `/api/chat`** (`agent/actor.py`, `agent/auth.py`): deterministic role-based tool filtering (`customer`, `outlet`, `admin_ho`, `admin_devops`) and tenant scoping.
- **Lazy Tool Registry & External MCP Client** (`agent/tool_registry.py`, `agent/mcp_client.py`): keeps LLM context compact via `discover_tools` and loads external MCP servers from `mcp_servers.yaml`.
- **Observability, Evals & Self-Engineer** (`agent/tracing.py`, `evals/replay.py`, `scripts/self_engineer.py`): optional LangSmith-compatible tracing, golden incident regression evals, and an isolated GitHub Actions Draft PR workflow (`.github/workflows/self-engineer.yml`).

---

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

### 2. Configure Environment & Policies
```bash
cp .env.example .env
# Edit .env with your Slack tokens, Gemini API key, GCP_PROJECT_ID, and channel IDs
# Edit policies.yaml and repos.yaml to match your services and repositories
```

### 3. Build Knowledge Base Index & Run Tests
```bash
python -m agent.ingest
pytest -q
```

### 4. Run Locally or Deploy to Cloud Run
```bash
# Local (Socket Mode)
APP_MODE=socket python app.py

# Local (Webhook FastAPI server)
APP_MODE=webhook uvicorn server:app --port 8080

# Deploy to Cloud Run via Cloud Build
gcloud builds submit --config cloudbuild.yaml .
```

### Required GCP IAM Roles (Least Privilege)
Grant these roles to your Cloud Run service account:
- `roles/monitoring.viewer` — Cloud Monitoring metrics & Golden Signals
- `roles/logging.viewer` — Cloud Logging RCA queries
- `roles/run.developer` — Cloud Run revision inspection, rollback, scale, and restart
- `roles/cloudbuild.builds.editor` — (optional) Cloud Build status & trigger execution
- `roles/datastore.user` — (optional) Firestore durable approvals & audit log

---

## Knowledge Base & Writing Documentation

The agent uses **stdlib BM25 retrieval over Markdown heading chunks** (`agent/retrieval.py`) — no external vector database required. Every factual answer cites its source document and section, and explicitly says *"I don't know based on the docs"* when nothing matches.

### How to Author Documentation
1. Organize Markdown files under `knowledge/` by category:
   ```text
   knowledge/
   ├── architecture/   # System diagrams, DB schemas, service maps
   ├── features/       # Product workflows, menu steps, web URLs
   └── runbooks/       # Incident triage & remediation SOPs
   ```
2. **Use `##` headings for each topic/section** — the indexer splits every `.md` file by `##` headings into searchable chunks:
   ```markdown
   # High HTTP 5xx Runbook

   ## Symptoms
   - Alert fires for HTTP 5xx > 0 on a Cloud Run service.

   ## Triage Steps
   1. Run `get_gcp_metrics` to inspect Latency p95, CPU/Memory, and Cloud SQL health.
   2. Run `get_ci_status` to check for deploys in the last 2 hours.
   3. If correlated with a recent deploy, call `propose_rollback`.
   ```
3. Rebuild the BM25 index after editing docs (also runs automatically during `docker build`):
   ```bash
   python -m agent.ingest
   ```

---

## MCP Knowledge Base Server (`mcp_kb_server.py`)

You can manage and update the knowledge base directly from your AI coding IDE (AI Coding Agent, Cursor, Claude Code, etc.) via the built-in **stdio MCP server** (`mcp_kb_server.py`).

### 1. Install MCP SDK
```bash
pip install mcp
```

### 2. Add to Your MCP Client Configuration
```json
{
  "mcpServers": {
    "ops-kb": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["/absolute/path/to/gcp-ai-agent/mcp_kb_server.py"],
      "env": {
        "OPS_KB_ROOT": "/absolute/path/to/gcp-ai-agent"
      }
    }
  }
}
```

### 3. Available MCP Tools
| Tool | Purpose |
|---|---|
| `list_kb_docs(category="")` | List Markdown files under `knowledge/` (optionally filtered by folder) |
| `read_kb_doc(rel_path)` | Read a specific document (e.g. `runbooks/example-runbook.md`) |
| `search_kb(query, top_k=5)` | Test BM25 search & citations against `data/kb_index.json` |
| `upsert_kb_section(rel_path, section_heading, content, doc_title="", url="")` | Create or update a `## section_heading` block (with optional URL) and **automatically rebuild** `data/kb_index.json` |
| `rebuild_kb_index()` | Force-rebuild `data/kb_index.json` from all files under `knowledge/` |

> **Tip:** When shipping a new feature or fixing a production incident, ask your coding assistant to call `upsert_kb_section` so your Slack DevOps Agent immediately learns the new runbook or workflow.

---

## Project Structure

```text
├── agent/
│   ├── devops/          # GCP Monitoring, Cloud Run v2, Cloud Build, FinOps Billing, Infra Health
│   ├── crew/            # CrewAI read-only multi-agent RCA
│   ├── graph.py         # LangGraph-compatible OpsIncidentGraph RCA engine
│   ├── actor.py         # Role-based access control & tenant scoping
│   ├── auth.py          # Stateless HS256 JWT verification for /api/chat
│   ├── tool_registry.py # Lazy tool discovery & output compaction
│   ├── mcp_client.py    # External MCP server client (mcp_servers.yaml)
│   ├── slash_commands.py# 0-token deterministic Slack slash commands
│   ├── deploy_router.py # Cloud Build deploy-notify webhook & Git trailer router
│   ├── learned_kb.py    # Permanent approval-gated Learned KB store
│   ├── approvals.py     # Approval store (SQLite / Firestore / Redis)
│   ├── guardrails.py    # Tool allowlist, channel guard, prompt-injection checks
│   ├── policies.py      # Per-service policy & scaling bounds validator
│   ├── log_router.py    # Inbound alert router + deploy correlation
│   ├── digest.py        # Scheduled executive & Golden Signals digest
│   ├── tracing.py       # Optional LangSmith-compatible tracing
│   └── tools.py         # Tool dispatcher + approval-gated executor
├── docs/                # GitHub Pages documentation site (yayanbachtiar.github.io/ai-agent-gcp)
├── evals/               # Golden incident dataset & replay evaluation harness
├── scripts/             # Guarded Self-Engineer (GitHub Issue -> Draft PR)
├── knowledge/           # Markdown runbooks & architecture docs (Hybrid BM25 + Embedding)
├── memory/              # Optional Markdown team context / incident notes
├── policies.yaml        # Per-service allowed actions & scaling bounds
├── repos.yaml           # Multi-repo registry (token env var references only)
├── cloudbuild.yaml      # Cloud Build CI/CD pipeline for Cloud Run
└── tests/               # Comprehensive pytest suite
```

---

## License & Disclaimer

Licensed under the [MIT License](./LICENSE).

*Disclaimer: This is an independent community open-source project and is not affiliated with, endorsed by, or sponsored by Google LLC or Google Cloud.*
