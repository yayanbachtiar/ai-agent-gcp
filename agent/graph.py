"""Deterministic Stateful Incident Investigation Graph (LangGraph-compatible).

Drop-in replacement / alternative to ``OpsIncidentCrew`` with the same
``.run(job_inputs) -> OpsAdvisoryReport`` contract:

Graph topology::

    triage  ──▶  gather_evidence (parallel fan-out)  ──▶  synthesize_rca
                      ├─ gcp_logs (read-only Cloud Logging)
                      ├─ db_findings (read-only order/fraud checks)
                      ├─ kb_docs (Hybrid BM25 + Semantic RAG)
                      └─ incident_history (IncidentStore + Slack recap)

Key advantages over black-box multi-agent loops:
- Deterministic node transitions and per-node error isolation.
- Parallel read-only evidence gathering (lower wall-clock latency).
- Single schema-validated LLM synthesis call via ``OpsAdvisorySchema`` (lower token cost).
- Per-node state checkpointing (Redis or in-memory) and ``@traceable`` spans.
- Uses ``langgraph.graph.StateGraph`` automatically when ``langgraph`` is installed,
  and runs the identical deterministic graph executor when absent.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, TypedDict

from .crew.crew import OpsAdvisoryReport, OpsAdvisorySchema, parse_advisory_output
from .crew.tools.gcp_log_tool import fetch_gcp_logs
from .crew.tools.incident_history_tool import fetch_incident_history
from .crew.tools.readonly_db_tool import run_order_fraud_checks
from .intent import extract_order_id, extract_service_hint, extract_time_window
from .llm import GeminiClient, estimate_cost_usd
from .tools import answer_from_docs
from .tracing import traceable


class IncidentGraphState(TypedDict, total=False):
    """Typed state flowing through the incident investigation graph."""

    job_id: str
    text: str
    intent: str
    time_window: str
    service_hint: str
    order_id: str | None
    prior_context: str
    lang: str
    triage: dict[str, Any]
    evidence: dict[str, str]
    checkpoints: list[dict[str, Any]]
    report: OpsAdvisoryReport | None
    error: str


def _clip(text: Any, limit: int = 2500) -> str:
    clean = str(text or "").strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3] + "..."


class OpsIncidentGraph:
    """Deterministic 3-node state graph for read-only incident RCA."""

    def __init__(
        self,
        settings,
        *,
        gcp_client=None,
        db=None,
        incident_store=None,
        slack_client=None,
        state_store=None,
        llm=None,
    ):
        self.settings = settings
        self.gcp_client = gcp_client
        self.db = db
        self.incident_store = incident_store
        self.slack_client = slack_client
        self.state_store = state_store
        self._llm = llm
        self.last_state: IncidentGraphState | None = None

    def _get_llm(self):
        if self._llm is None:
            model = (
                getattr(self.settings, "crew_llm_model", "")
                or getattr(self.settings, "gemini_model", "gemini-2.5-flash")
            )
            self._llm = GeminiClient(self.settings.gemini_api_key, model)
        return self._llm

    def _save_checkpoint(self, state: IncidentGraphState, node: str, latency_ms: int, ok: bool) -> None:
        entry = {"node": node, "latency_ms": latency_ms, "ok": ok}
        checkpoints = list(state.get("checkpoints") or [])
        checkpoints.append(entry)
        state["checkpoints"] = checkpoints

        job_id = str(state.get("job_id") or "").strip()
        if job_id and self.state_store is not None and hasattr(self.state_store, "set_job_status"):
            try:
                self.state_store.set_job_status(
                    job_id,
                    f"node:{node}",
                    meta={"checkpoints": checkpoints},
                )
            except Exception:  # noqa: BLE001 - checkpoint persistence must never crash run
                pass

    # ------------------------------------------------------------------
    # Graph Nodes
    # ------------------------------------------------------------------

    @traceable(name="ops_incident_graph.triage", run_type="chain")
    def _node_triage(self, state: IncidentGraphState) -> IncidentGraphState:
        started = time.monotonic()
        text = str(state.get("text") or "").strip()
        intent = str(state.get("intent") or "incident_investigation").strip()
        service_hint = str(state.get("service_hint") or "").strip() or (
            extract_service_hint(text) or ""
        )
        order_id = state.get("order_id") or extract_order_id(text)
        period, parsed_hours = extract_time_window(text)
        hours = parsed_hours or int(getattr(self.settings, "gcp_logging_default_hours", 1) or 1)

        state["service_hint"] = service_hint
        state["order_id"] = order_id
        state["triage"] = {
            "service_hint": service_hint,
            "order_id": order_id,
            "period": period or "today",
            "hours": hours,
            "needs_logs": True,
            "needs_db": bool(order_id),
            "needs_kb": True,
            "needs_history": intent == "error_summary" or bool(self.incident_store is not None),
        }
        self._save_checkpoint(state, "triage", round((time.monotonic() - started) * 1000), True)
        return state

    @traceable(name="ops_incident_graph.gather_evidence", run_type="chain")
    def _node_gather_evidence(self, state: IncidentGraphState) -> IncidentGraphState:
        started = time.monotonic()
        triage = state.get("triage") or {}
        text = str(state.get("text") or "")
        service_hint = str(triage.get("service_hint") or "")
        order_id = triage.get("order_id")
        hours = int(triage.get("hours") or 1)
        period = str(triage.get("period") or "today")

        tasks: dict[str, Any] = {}
        if triage.get("needs_logs", True):
            tasks["gcp_logs"] = lambda: fetch_gcp_logs(
                service_name=service_hint,
                severity="ERROR",
                hours=hours,
                limit=int(getattr(self.settings, "gcp_logging_max_entries", 25) or 25),
                project_id=(
                    getattr(self.settings, "gcp_logging_project_id", "")
                    or getattr(self.settings, "gcp_project_id", "")
                ),
                client=self.gcp_client,
            )
        if triage.get("needs_db") and order_id:
            tasks["db_findings"] = lambda: run_order_fraud_checks(
                str(order_id),
                settings=self.settings,
                db=self.db,
            )
        if triage.get("needs_kb", True):
            def _fetch_kb() -> str:
                kb = answer_from_docs(
                    f"{service_hint} {text}".strip(),
                    docs_dir=getattr(self.settings, "docs_dir", "knowledge"),
                    settings=self.settings,
                )
                return kb.get("text", "") if kb.get("found") else "(no relevant KB docs)"

            tasks["kb_docs"] = _fetch_kb
        if triage.get("needs_history", False):
            def _fetch_hist() -> str:
                data = fetch_incident_history(
                    self.settings,
                    period=period,
                    hours=hours,
                    service=service_hint,
                    incident_store=self.incident_store,
                    slack_client=self.slack_client,
                    include_slack_history=False,
                )
                return json.dumps(data, ensure_ascii=False, default=str)

            tasks["incident_history"] = _fetch_hist

        evidence: dict[str, str] = {}
        if tasks:
            with ThreadPoolExecutor(max_workers=min(4, len(tasks))) as pool:
                futures = {pool.submit(fn): key for key, fn in tasks.items()}
                for fut in as_completed(futures):
                    key = futures[fut]
                    try:
                        evidence[key] = _clip(fut.result(), 2500)
                    except Exception as exc:  # noqa: BLE001 - isolate branch failures
                        evidence[key] = json.dumps({"ok": False, "error": str(exc)})

        state["evidence"] = evidence
        self._save_checkpoint(
            state, "gather_evidence", round((time.monotonic() - started) * 1000), True
        )
        return state

    @traceable(name="ops_incident_graph.synthesize_rca", run_type="chain")
    def _node_synthesize_rca(self, state: IncidentGraphState) -> IncidentGraphState:
        started = time.monotonic()
        lang = str(state.get("lang") or "id")
        lang_label = "Bahasa Indonesia" if lang == "id" else "English"
        evidence = state.get("evidence") or {}
        prior = str(state.get("prior_context") or "").strip()

        system = (
            "You are a Senior SRE & Incident Response Engineer. "
            f"Susun Root Cause Analysis (RCA) yang akurat, teknis, dan actionable dalam {lang_label} "
            "HANYA berdasarkan bukti telemetry, database, KB, dan konteks yang diberikan. "
            "Jangan mengarang fakta. Kembalikan JSON valid sesuai OpsAdvisorySchema."
        )
        prompt_parts = [
            f"Incident / Request:\n{state.get('text', '')}",
            f"Service Hint: {state.get('service_hint') or '(unknown)'}",
            f"Order ID: {state.get('order_id') or '(none)'}",
            f"Time Window: {state.get('time_window') or 'today'}",
        ]
        if prior:
            prompt_parts.append(f"Prior Session Context:\n{_clip(prior, 2000)}")
        for label, key in (
            ("GCP Cloud Logging Findings", "gcp_logs"),
            ("Read-Only DB / Fraud Findings", "db_findings"),
            ("Knowledge Base / Runbooks", "kb_docs"),
            ("Recent Incident History", "incident_history"),
        ):
            if evidence.get(key):
                prompt_parts.append(f"{label}:\n{evidence[key]}")
        prompt = "\n\n".join(prompt_parts)

        llm = self._get_llm()
        model_name = (
            getattr(llm, "model", "")
            or getattr(self.settings, "crew_llm_model", "")
            or getattr(self.settings, "gemini_model", "gemini-2.5-flash")
        )

        raw: str | dict | OpsAdvisorySchema
        if hasattr(llm, "generate_structured"):
            try:
                raw = llm.generate_structured(
                    prompt, OpsAdvisorySchema, system_instruction=system
                )
            except Exception:  # noqa: BLE001 - fall back to plain text generation
                raw = llm.generate(prompt, system_instruction=system)
        else:
            raw = llm.generate(prompt, system_instruction=system)

        latency_ms = round((time.monotonic() - started) * 1000)
        usage = getattr(llm, "last_usage", None) or {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0) + int(usage.get("thoughts_tokens") or 0)
        tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
        cost_usd = float(
            usage.get("cost_usd")
            or estimate_cost_usd(model_name, input_tokens=in_tok, output_tokens=out_tok).get(
                "cost_usd", 0.0
            )
            or 0.0
        )

        report = parse_advisory_output(
            raw,
            total_tokens=tot_tok,
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            model=model_name,
        )
        if not report.log_summary and evidence.get("gcp_logs"):
            report.log_summary = _clip(evidence["gcp_logs"], 1200)
        if not report.db_findings and evidence.get("db_findings"):
            report.db_findings = _clip(evidence["db_findings"], 1200)

        state["report"] = report
        self._save_checkpoint(state, "synthesize_rca", latency_ms, True)
        return state

    # ------------------------------------------------------------------
    # Graph Executor (native LangGraph if installed, else built-in runner)
    # ------------------------------------------------------------------

    def _run_compiled_graph(self, initial_state: IncidentGraphState) -> IncidentGraphState:
        try:
            from langgraph.graph import END, START, StateGraph  # type: ignore[import-not-found]

            builder = StateGraph(IncidentGraphState)
            builder.add_node("triage", self._node_triage)
            builder.add_node("gather_evidence", self._node_gather_evidence)
            builder.add_node("synthesize_rca", self._node_synthesize_rca)
            builder.add_edge(START, "triage")
            builder.add_edge("triage", "gather_evidence")
            builder.add_edge("gather_evidence", "synthesize_rca")
            builder.add_edge("synthesize_rca", END)
            compiled = builder.compile()
            return compiled.invoke(initial_state)
        except ImportError:
            state = self._node_triage(initial_state)
            state = self._node_gather_evidence(state)
            state = self._node_synthesize_rca(state)
            return state

    @traceable(name="ops_incident_graph.run", run_type="chain")
    def run(self, job_inputs: dict) -> OpsAdvisoryReport:
        """Execute the deterministic incident graph and return :class:`OpsAdvisoryReport`."""
        started = time.monotonic()
        initial_state: IncidentGraphState = {
            "job_id": str(job_inputs.get("job_id") or ""),
            "text": str(job_inputs.get("text") or ""),
            "intent": str(job_inputs.get("intent") or "incident_investigation"),
            "time_window": str(job_inputs.get("time_window") or "today"),
            "service_hint": str(job_inputs.get("service_hint") or ""),
            "order_id": job_inputs.get("order_id"),
            "prior_context": str(job_inputs.get("prior_context") or ""),
            "lang": str(job_inputs.get("lang") or "id"),
            "checkpoints": [],
        }
        final_state = self._run_compiled_graph(initial_state)
        self.last_state = final_state
        report = final_state.get("report")
        if report is None:
            raise RuntimeError("OpsIncidentGraph finished without producing a report")
        report.latency_ms = round((time.monotonic() - started) * 1000)
        return report
