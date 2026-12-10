"""CrewAI orchestration for read-only Incident Investigation & Root-Cause Advisory."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
import time

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..llm import estimate_cost_usd
from ..repo_registry import RepoRegistry
from ..tracing import traceable
from .tools.firebase_sync_tool import build_firebase_sync_tool
from .tools.gcp_log_tool import build_gcp_log_tool
from .tools.incident_history_tool import build_incident_history_tool
from .tools.kb_tool import build_kb_tool
from .tools.readonly_db_tool import build_order_fraud_check_tool, build_readonly_db_tool
from .tools.repo_read_tool import build_repo_read_tool

_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)
_VALID_SEVERITIES = frozenset({"low", "medium", "high", "critical"})


class CodeLocationSchema(BaseModel):
    """Structured source-code location identified during root-cause analysis."""

    model_config = ConfigDict(extra="ignore")

    file: str
    line: int | str | None = None
    reason: str = ""
    snippet: str = ""


class OpsAdvisorySchema(BaseModel):
    """Pydantic schema for Gemini native Structured Output & CrewAI validation."""

    model_config = ConfigDict(extra="ignore")

    severity: str = "medium"
    summary_and_impact: str = "Investigation completed."
    suspected_root_cause: str = (
        "Unable to isolate a definitive root cause from available telemetry."
    )
    recommended_fix: str = (
        "Review the findings above and inspect the affected service manually."
    )
    clarifying_question: str = (
        "Are there specific order/user IDs, vendors, or timeframes you want me to drill into next?"
    )
    log_summary: str = ""
    db_findings: str = ""
    needs_code_fix: bool = False
    target_repo_key: str = ""
    issue_title: str = ""
    code_locations: list[CodeLocationSchema] = Field(default_factory=list)
    task_breakdown: list[str] = Field(default_factory=list)
    verification_steps: list[str] = Field(default_factory=list)

    @field_validator("severity", mode="before")
    @classmethod
    def _validate_severity(cls, value):
        sev = str(value or "medium").strip().lower()
        return sev if sev in _VALID_SEVERITIES else "medium"

    @field_validator("needs_code_fix", mode="before")
    @classmethod
    def _validate_needs_code_fix(cls, value):
        return _parse_bool(value)

    @field_validator("task_breakdown", "verification_steps", mode="before")
    @classmethod
    def _validate_str_lists(cls, value):
        return _parse_str_list(value)

    @field_validator("code_locations", mode="before")
    @classmethod
    def _validate_code_locations(cls, value):
        return _parse_code_locations(value)


@dataclass
class OpsAdvisoryReport:
    """Structured 4-part advisory output produced by ``root_cause_advisor``."""

    severity: str
    summary_and_impact: str
    suspected_root_cause: str
    recommended_fix: str
    clarifying_question: str
    log_summary: str = ""
    db_findings: str = ""
    needs_code_fix: bool = False
    target_repo_key: str = ""
    issue_title: str = ""
    code_locations: list[dict] = field(default_factory=list)
    task_breakdown: list[str] = field(default_factory=list)
    verification_steps: list[str] = field(default_factory=list)
    raw_output: str = ""
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    model: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return bool(val)


def _parse_str_list(val) -> list[str]:
    if not val:
        return []
    if isinstance(val, str):
        return [line.strip("-• ").strip() for line in val.splitlines() if line.strip()]
    if isinstance(val, list):
        return [str(item).strip() for item in val if str(item).strip()]
    return []


def _parse_code_locations(val) -> list[dict]:
    if not isinstance(val, list):
        return []
    out: list[dict] = []
    for item in val:
        if isinstance(item, dict) and item.get("file"):
            loc: dict = {"file": str(item["file"]).strip()}
            if item.get("line") is not None and str(item.get("line")).strip():
                loc["line"] = item["line"]
            if item.get("reason"):
                loc["reason"] = str(item["reason"]).strip()
            if item.get("snippet"):
                loc["snippet"] = str(item["snippet"]).strip()
            out.append(loc)
        elif isinstance(item, str) and item.strip():
            out.append({"file": item.strip()})
    return out


def _extract_json_dict(raw: str) -> dict | None:
    text = (raw or "").strip()
    if not text:
        return None
    fenced = _JSON_FENCE_RE.search(text)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def parse_advisory_output(
    raw: str | dict | OpsAdvisorySchema,
    *,
    total_tokens: int = 0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cost_usd: float = 0.0,
    latency_ms: int = 0,
    model: str = "",
) -> OpsAdvisoryReport:
    """Parse ``root_cause_advisor`` output into a validated :class:`OpsAdvisoryReport`."""
    schema_obj: OpsAdvisorySchema | None = None
    raw_text = ""

    if isinstance(raw, OpsAdvisorySchema):
        schema_obj = raw
        raw_text = raw.model_dump_json()
    else:
        if isinstance(raw, dict):
            data = dict(raw)
            raw_text = json.dumps(raw, ensure_ascii=False, default=str)
        else:
            raw_text = str(raw or "")
            data = _extract_json_dict(raw_text)

        if data is not None:
            normalized = {
                "severity": data.get("severity", "medium"),
                "summary_and_impact": (
                    data.get("summary_and_impact")
                    or data.get("summary")
                    or "Investigation completed."
                ),
                "suspected_root_cause": (
                    data.get("suspected_root_cause")
                    or data.get("root_cause")
                    or "Unable to isolate a definitive root cause from available telemetry."
                ),
                "recommended_fix": (
                    data.get("recommended_fix")
                    or data.get("remediation_plan")
                    or "Review the findings above and inspect the affected service manually."
                ),
                "clarifying_question": (
                    data.get("clarifying_question")
                    or data.get("next_step_prompt")
                    or "Are there specific order/user IDs, vendors, or timeframes you want me to drill into next?"
                ),
                "log_summary": data.get("log_summary") or "",
                "db_findings": data.get("db_findings") or "",
                "needs_code_fix": data.get("needs_code_fix", False),
                "target_repo_key": data.get("target_repo_key") or data.get("target_repo") or "",
                "issue_title": data.get("issue_title") or "",
                "code_locations": data.get("code_locations") or [],
                "task_breakdown": data.get("task_breakdown") or [],
                "verification_steps": data.get("verification_steps") or [],
            }
            try:
                schema_obj = OpsAdvisorySchema.model_validate(normalized)
            except Exception:  # noqa: BLE001 - fall back to plain text wrapper
                schema_obj = None

    if schema_obj is not None:
        return OpsAdvisoryReport(
            severity=schema_obj.severity,
            summary_and_impact=schema_obj.summary_and_impact.strip(),
            suspected_root_cause=schema_obj.suspected_root_cause.strip(),
            recommended_fix=schema_obj.recommended_fix.strip(),
            clarifying_question=schema_obj.clarifying_question.strip(),
            log_summary=schema_obj.log_summary.strip(),
            db_findings=schema_obj.db_findings.strip(),
            needs_code_fix=schema_obj.needs_code_fix,
            target_repo_key=schema_obj.target_repo_key.strip(),
            issue_title=schema_obj.issue_title.strip(),
            code_locations=[
                loc.model_dump(exclude_none=True, exclude_defaults=True)
                for loc in schema_obj.code_locations
            ],
            task_breakdown=list(schema_obj.task_breakdown),
            verification_steps=list(schema_obj.verification_steps),
            raw_output=raw_text,
            total_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            model=model,
        )

    clean = raw_text.strip() or "No advisory output was returned by the crew."
    return OpsAdvisoryReport(
        severity="medium",
        summary_and_impact=clean[:1500],
        suspected_root_cause="See summary above (agent did not emit structured JSON).",
        recommended_fix="Review the investigation notes above before applying any manual mitigation.",
        clarifying_question="Which service, endpoint, or transaction ID should we inspect next?",
        raw_output=raw_text,
        total_tokens=total_tokens,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        model=model,
    )


def load_crew_yaml(filename: str) -> dict:
    """Load YAML agent/task definitions from ``agent/crew/config/``."""
    path = os.path.join(_CONFIG_DIR, filename)
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"invalid YAML mapping in {path}")
    return data


class OpsIncidentCrew:
    """Sequential 3-agent CrewAI pipeline (strictly read-only + cost-bounded)."""

    def __init__(
        self,
        settings,
        *,
        gcp_client=None,
        firebase_client=None,
        db=None,
        repo_client=None,
        incident_store=None,
        slack_client=None,
        llm=None,
        crew_runner=None,
    ):
        self.settings = settings
        self.gcp_client = gcp_client
        self.firebase_client = firebase_client
        self.db = db
        self.repo_client = repo_client
        self.incident_store = incident_store
        self.slack_client = slack_client
        self._llm = llm
        self._crew_runner = crew_runner

        # Enforce hard loop & rate limits from operational constraints.
        self.max_iter = min(max(1, int(getattr(settings, "crew_max_iter", 5))), 5)
        self.max_rpm = max(1, int(getattr(settings, "crew_max_rpm", 10)))
        self.verbose = bool(getattr(settings, "crew_verbose", False))

        self.agents_config = load_crew_yaml("agents.yaml")
        self.tasks_config = load_crew_yaml("tasks.yaml")
        self.tools_by_agent = self._build_tools()

    def _build_tools(self) -> dict[str, list]:
        gcp_tool = build_gcp_log_tool(self.settings, client=self.gcp_client)
        firebase_tool = build_firebase_sync_tool(self.settings, client=self.firebase_client)
        incident_tool = build_incident_history_tool(
            self.settings,
            incident_store=self.incident_store,
            slack_client=self.slack_client,
        )
        ro_db_tool = build_readonly_db_tool(self.settings, db=self.db)
        order_tool = build_order_fraud_check_tool(self.settings, db=self.db)
        kb_tool = build_kb_tool(self.settings)
        repo_tool = build_repo_read_tool(self.settings, client=self.repo_client)
        return {
            "log_investigator": [gcp_tool, firebase_tool, incident_tool],
            "db_fraud_analyst": [ro_db_tool, order_tool, kb_tool],
            "root_cause_advisor": [repo_tool, kb_tool, incident_tool],
            "incident_summarizer": [incident_tool, gcp_tool, kb_tool],
        }

    def _build_llm(self):
        if self._llm is not None:
            return self._llm
        from crewai import LLM

        model_name = (
            getattr(self.settings, "crew_llm_model", "").strip()
            or f"gemini/{getattr(self.settings, 'gemini_model', 'gemini-2.5-flash')}"
        )
        return LLM(
            model=model_name,
            api_key=getattr(self.settings, "gemini_api_key", ""),
        )

    def build_crew(self, *, mode: str = "investigate"):
        """Instantiate the CrewAI Agent, Task, and sequential Crew objects.

        ``mode="summary"`` builds a fast 1-agent ``incident_summarizer`` crew
        focused on error recaps & trends; ``mode="investigate"`` builds the
        full 3-agent root-cause investigation pipeline.
        """
        from crewai import Agent, Crew, Process, Task

        llm = self._build_llm()

        if mode == "summary":
            cfg = self.agents_config["incident_summarizer"]
            summarizer = Agent(
                role=cfg["role"],
                goal=cfg["goal"],
                backstory=cfg["backstory"],
                tools=self.tools_by_agent["incident_summarizer"],
                llm=llm,
                max_iter=self.max_iter,
                max_rpm=self.max_rpm,
                allow_delegation=False,
                verbose=self.verbose,
            )
            t_cfg = self.tasks_config["summarize_incidents_task"]
            task = Task(
                description=t_cfg["description"],
                expected_output=t_cfg["expected_output"],
                agent=summarizer,
            )
            return Crew(
                agents=[summarizer],
                tasks=[task],
                process=Process.sequential,
                max_rpm=self.max_rpm,
                memory=False,
                verbose=self.verbose,
            )

        agents: dict[str, Agent] = {}
        for agent_name in ("log_investigator", "db_fraud_analyst", "root_cause_advisor"):
            cfg = self.agents_config[agent_name]
            agents[agent_name] = Agent(
                role=cfg["role"],
                goal=cfg["goal"],
                backstory=cfg["backstory"],
                tools=self.tools_by_agent[agent_name],
                llm=llm,
                max_iter=self.max_iter,
                max_rpm=self.max_rpm,
                allow_delegation=False,
                verbose=self.verbose,
            )

        t1_cfg = self.tasks_config["investigate_logs_task"]
        t1 = Task(
            description=t1_cfg["description"],
            expected_output=t1_cfg["expected_output"],
            agent=agents["log_investigator"],
        )
        t2_cfg = self.tasks_config["analyze_db_and_fraud_task"]
        t2 = Task(
            description=t2_cfg["description"],
            expected_output=t2_cfg["expected_output"],
            agent=agents["db_fraud_analyst"],
            context=[t1],
        )
        t3_cfg = self.tasks_config["advise_root_cause_task"]
        t3 = Task(
            description=t3_cfg["description"],
            expected_output=t3_cfg["expected_output"],
            agent=agents["root_cause_advisor"],
            context=[t1, t2],
        )
        return Crew(
            agents=list(agents.values()),
            tasks=[t1, t2, t3],
            process=Process.sequential,
            max_rpm=self.max_rpm,
            memory=False,
            verbose=self.verbose,
        )

    @traceable(name="ops_incident_crew.run", run_type="chain")
    def run(self, job_inputs: dict) -> OpsAdvisoryReport:
        """Run the investigation or summary crew and return an :class:`OpsAdvisoryReport`."""
        intent = str(job_inputs.get("intent") or "").strip().lower()
        mode = str(job_inputs.get("mode") or "").strip().lower()
        if not mode:
            mode = "summary" if intent == "error_summary" else "investigate"

        inputs = {
            "user_query": str(job_inputs.get("text") or job_inputs.get("user_query") or ""),
            "service_hint": str(job_inputs.get("service_hint") or "none specified"),
            "order_id": str(job_inputs.get("order_id") or "none specified"),
            "prior_context": str(job_inputs.get("prior_context") or "None (initial turn)."),
            "lang": str(job_inputs.get("lang") or "en"),
            "time_window": str(job_inputs.get("time_window") or "today"),
            "available_repos": RepoRegistry.from_settings(self.settings).describe_for_prompt(),
            "mode": mode,
        }
        started = time.monotonic()
        model_name = (
            getattr(self.settings, "crew_llm_model", "").strip()
            or getattr(self.settings, "gemini_model", "gemini-2.5-flash")
        )
        if model_name.startswith("gemini/"):
            model_name = model_name[len("gemini/"):]

        result_obj = None
        if self._crew_runner is not None:
            raw = self._crew_runner(inputs, self)
            result_obj = raw
        else:
            crew = self.build_crew(mode=mode)
            result = crew.kickoff(inputs=inputs)
            result_obj = result
            raw = getattr(result, "raw", None) or str(result)

        latency_ms = round((time.monotonic() - started) * 1000)

        # Extract token usage if available from CrewOutput or test mock
        token_usage = getattr(result_obj, "token_usage", None)
        if token_usage is None and isinstance(result_obj, dict):
            token_usage = result_obj.get("token_usage")

        prompt_tokens = int(
            getattr(token_usage, "prompt_tokens", 0)
            or (token_usage.get("prompt_tokens") if isinstance(token_usage, dict) else 0)
            or 0
        )
        completion_tokens = int(
            getattr(token_usage, "completion_tokens", 0)
            or (token_usage.get("completion_tokens") if isinstance(token_usage, dict) else 0)
            or 0
        )
        total_tokens = int(
            getattr(token_usage, "total_tokens", 0)
            or (token_usage.get("total_tokens") if isinstance(token_usage, dict) else 0)
            or (prompt_tokens + completion_tokens)
        )

        cost_data = estimate_cost_usd(
            model_name, input_tokens=prompt_tokens, output_tokens=completion_tokens
        )
        cost_usd = float(cost_data.get("cost_usd", 0.0) or 0.0)

        return parse_advisory_output(
            str(raw),
            total_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            model=model_name,
        )
