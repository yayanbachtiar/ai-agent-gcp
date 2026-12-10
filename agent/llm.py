"""Gemini client wrapper (google-genai) with native function calling & cost tracking.

Thin on purpose: the agent logic lives in ``app.py`` and ``tools.py``; this
module handles:
1. Plain text generation (``generate``)
2. Native Gemini function calling (``generate_with_tools``) with automatic
   function calling disabled so our code enforces the allowlist + approval gate.
3. Per-call token usage & estimated USD cost tracking (``estimate_cost_usd``,
   ``extract_usage``, ``last_usage``, optional ``on_usage`` callback).

The ``google.genai`` import is lazy so importing this module never fails when
the package is absent — construction raises a clear error instead.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from .tracing import traceable


# ---------------------------------------------------------------------------
# Model pricing (USD per 1,000,000 tokens)
# ---------------------------------------------------------------------------
# Ordered from most specific prefix to least specific so prefix matching picks
# e.g. "gemini-2.5-flash-lite" before "gemini-2.5-flash".
MODEL_PRICING_PER_1M: tuple[tuple[str, dict[str, float]], ...] = (
    # Gemini 4.x
    ("gemini-4-hydrogen", {"input": 1.50, "output": 7.50, "cached_input": 0.15}),
    ("gemini-4-neon", {"input": 3.00, "output": 15.00, "cached_input": 0.30}),
    ("gemini-4-argon", {"input": 2.00, "output": 10.00, "cached_input": 0.20}),
    ("gemini-4-carbon", {"input": 2.00, "output": 10.00, "cached_input": 0.20}),
    # Gemini 3.x
    ("gemini-3.8-flash", {"input": 0.75, "output": 3.75, "cached_input": 0.075}),
    ("gemini-3.7-flash", {"input": 0.75, "output": 3.75, "cached_input": 0.075}),
    ("gemini-3.6-flash", {"input": 0.75, "output": 3.75, "cached_input": 0.075}),
    ("gemini-3.5-flash-lite", {"input": 0.30, "output": 2.50, "cached_input": 0.03}),
    ("gemini-3.1-flash-lite", {"input": 0.25, "output": 1.50, "cached_input": 0.025}),
    ("gemini-3.1-pro", {"input": 2.00, "output": 12.00, "cached_input": 0.20}),
    ("gemini-3-flash", {"input": 0.50, "output": 3.00, "cached_input": 0.05}),
    ("gemini-3.0-flash", {"input": 0.50, "output": 3.00, "cached_input": 0.05}),
    # Gemini 2.5 / 2.0 / 1.5
    ("gemini-2.5-flash-lite", {"input": 0.10, "output": 0.40, "cached_input": 0.025}),
    ("gemini-2.5-flash", {"input": 0.30, "output": 2.50, "cached_input": 0.075}),
    ("gemini-2.5-pro", {"input": 1.25, "output": 10.00, "cached_input": 0.3125}),
    ("gemini-2.0-flash-lite", {"input": 0.075, "output": 0.30, "cached_input": 0.01875}),
    ("gemini-2.0-flash", {"input": 0.10, "output": 0.40, "cached_input": 0.025}),
    ("gemini-1.5-flash", {"input": 0.075, "output": 0.30, "cached_input": 0.01875}),
    ("gemini-1.5-pro", {"input": 1.25, "output": 5.00, "cached_input": 0.3125}),
)

_ARRAY_ARG_NAMES = frozenset({"urls", "paths", "evidence_columns"})


def lookup_model_pricing(model: str) -> dict[str, float] | None:
    """Return per-1M-token USD pricing for *model* (prefix match), or None."""
    normalized = (model or "").strip().lower()
    for strip_prefix in ("models/", "gemini/"):
        if normalized.startswith(strip_prefix):
            normalized = normalized[len(strip_prefix):]
    for prefix, rates in MODEL_PRICING_PER_1M:
        if normalized.startswith(prefix):
            return rates
    return None


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
) -> dict[str, Any]:
    """Compute per-call USD cost from token counts and known Gemini pricing.

    ``cached_tokens`` are subtracted from ``input_tokens`` and billed at the
    discounted cached-input rate. Unknown models return ``cost_usd: 0.0`` with
    ``pricing_known: False`` so logging never crashes.
    """
    in_tok = max(0, int(input_tokens or 0))
    out_tok = max(0, int(output_tokens or 0))
    cache_tok = min(in_tok, max(0, int(cached_tokens or 0)))
    billable_in = max(0, in_tok - cache_tok)

    rates = lookup_model_pricing(model)
    if rates is None:
        return {
            "model": model,
            "input_tokens": in_tok,
            "cached_tokens": cache_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "input_cost_usd": 0.0,
            "output_cost_usd": 0.0,
            "cost_usd": 0.0,
            "pricing_known": False,
        }

    input_cost = (
        billable_in * rates["input"] + cache_tok * rates.get("cached_input", rates["input"])
    ) / 1_000_000.0
    output_cost = (out_tok * rates["output"]) / 1_000_000.0
    total_cost = input_cost + output_cost
    return {
        "model": model,
        "input_tokens": in_tok,
        "cached_tokens": cache_tok,
        "output_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
        "input_cost_usd": round(input_cost, 8),
        "output_cost_usd": round(output_cost, 8),
        "cost_usd": round(total_cost, 8),
        "pricing_known": True,
    }


def extract_usage(
    response: Any,
    model: str,
    *,
    latency_ms: int = 0,
    call_type: str = "generate",
) -> dict[str, Any]:
    """Extract token usage + estimated USD cost from a Gemini response object."""
    meta = getattr(response, "usage_metadata", None)
    prompt_tokens = int(getattr(meta, "prompt_token_count", 0) or 0) if meta else 0
    candidates_tokens = int(getattr(meta, "candidates_token_count", 0) or 0) if meta else 0
    thoughts_tokens = int(getattr(meta, "thoughts_token_count", 0) or 0) if meta else 0
    cached_tokens = int(getattr(meta, "cached_content_token_count", 0) or 0) if meta else 0
    # Gemini 2.5 bills thinking tokens at the output token rate.
    billable_output = candidates_tokens + thoughts_tokens

    usage = estimate_cost_usd(
        model,
        input_tokens=prompt_tokens,
        output_tokens=billable_output,
        cached_tokens=cached_tokens,
    )
    usage["thoughts_tokens"] = thoughts_tokens
    usage["latency_ms"] = max(0, int(latency_ms))
    usage["call_type"] = call_type
    return usage


def to_gemini_tool_declarations(tool_schemas: list[dict]) -> list[dict[str, Any]]:
    """Convert internal ``TOOL_SCHEMAS`` entries to JSON-Schema declarations."""
    declarations: list[dict[str, Any]] = []
    for schema in tool_schemas or []:
        name = str(schema.get("name") or "").strip()
        if not name:
            continue
        description = str(schema.get("description") or "").strip()
        args_spec = schema.get("args") or {}
        properties: dict[str, Any] = {}
        required: list[str] = []
        for arg_name, arg_desc in args_spec.items():
            desc_text = str(arg_desc or "")
            if arg_name in _ARRAY_ARG_NAMES:
                properties[arg_name] = {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": desc_text,
                }
            else:
                properties[arg_name] = {
                    "type": "string",
                    "description": desc_text,
                }
            if "optional" not in desc_text.lower():
                required.append(arg_name)
        json_schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
        }
        if required:
            json_schema["required"] = required
        declarations.append(
            {
                "name": name,
                "description": description,
                "parameters_json_schema": json_schema,
            }
        )
    return declarations


class GeminiClient:
    """Wrapper around the Gemini ``generate_content`` API with cost tracking."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        *,
        on_usage: Callable[[dict[str, Any]], None] | None = None,
    ):
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.api_key = api_key
        self.model = model
        self._on_usage = on_usage
        self.last_usage: dict[str, Any] | None = None
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - missing dependency
            raise RuntimeError(
                "google-genai is not installed; run: pip install -r requirements.txt"
            ) from exc
        self._client = genai.Client(api_key=api_key)

    def _record_usage(self, usage: dict[str, Any]) -> None:
        self.last_usage = usage
        if self._on_usage is not None:
            try:
                self._on_usage(usage)
            except Exception:  # noqa: BLE001 - telemetry must never crash a turn
                pass

    @traceable(name="gemini.generate", run_type="llm")
    def generate(self, prompt: str, system_instruction: str | None = None) -> str:
        """Return the model's text reply for ``prompt`` and record call cost."""
        from google.genai import types

        config = None
        if system_instruction:
            config = types.GenerateContentConfig(system_instruction=system_instruction)
        started = time.monotonic()
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=prompt, config=config
            )
        except Exception as exc:  # noqa: BLE001 - surface as a plain error
            raise RuntimeError(f"Gemini request failed: {exc}") from exc
        latency_ms = round((time.monotonic() - started) * 1000)
        self._record_usage(
            extract_usage(response, self.model, latency_ms=latency_ms, call_type="generate")
        )
        text = (response.text or "").strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response")
        return text

    @traceable(name="gemini.generate_structured", run_type="llm")
    def generate_structured(
        self,
        prompt: str,
        response_schema: Any,
        system_instruction: str | None = None,
    ) -> Any:
        """Return a schema-validated structured output using Gemini JSON schema mode."""
        from google.genai import types

        config_kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": response_schema,
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        config = types.GenerateContentConfig(**config_kwargs)

        started = time.monotonic()
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=prompt, config=config
            )
        except Exception as exc:  # noqa: BLE001 - surface as a plain error
            raise RuntimeError(f"Gemini structured request failed: {exc}") from exc
        latency_ms = round((time.monotonic() - started) * 1000)
        self._record_usage(
            extract_usage(
                response,
                self.model,
                latency_ms=latency_ms,
                call_type="generate_structured",
            )
        )

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            return parsed

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise RuntimeError("Gemini returned an empty structured response")
        if hasattr(response_schema, "model_validate_json"):
            return response_schema.model_validate_json(text)
        return json.loads(text)

    @traceable(name="gemini.generate_with_tools", run_type="llm")
    def generate_with_tools(
        self,
        contents: Any,
        tools: list[dict],
        system_instruction: str | None = None,
    ) -> dict[str, Any]:
        """Run one Gemini turn with native function calling enabled.

        Automatic function calling is explicitly disabled so the caller
        enforces the tool allowlist, approval gate, and audit trail.

        Returns::
            {
                "text": str,
                "tool_calls": [{"name": str, "args": dict}, ...],
                "usage": dict,
                "raw_content": Content | None,
            }
        """
        from google.genai import types

        declarations = [
            types.FunctionDeclaration(**decl)
            for decl in to_gemini_tool_declarations(tools)
        ]
        config_kwargs: dict[str, Any] = {}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if declarations:
            config_kwargs["tools"] = [types.Tool(function_declarations=declarations)]
            config_kwargs["automatic_function_calling"] = (
                types.AutomaticFunctionCallingConfig(disable=True)
            )
        config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

        started = time.monotonic()
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=contents, config=config
            )
        except Exception as exc:  # noqa: BLE001 - surface as a plain error
            raise RuntimeError(f"Gemini request failed: {exc}") from exc
        latency_ms = round((time.monotonic() - started) * 1000)
        usage = extract_usage(
            response, self.model, latency_ms=latency_ms, call_type="generate_with_tools"
        )
        self._record_usage(usage)

        raw_calls = getattr(response, "function_calls", None) or []
        tool_calls = [
            {"name": str(fc.name), "args": dict(fc.args or {})}
            for fc in raw_calls
            if getattr(fc, "name", None)
        ]
        candidates = getattr(response, "candidates", None) or []
        raw_content = getattr(candidates[0], "content", None) if candidates else None
        text = ""
        if not tool_calls:
            try:
                text = (response.text or "").strip()
            except Exception:  # noqa: BLE001
                text = ""
        return {
            "text": text,
            "tool_calls": tool_calls,
            "usage": usage,
            "raw_content": raw_content,
        }

    @staticmethod
    def build_function_response_content(results: list[tuple[str, dict]]) -> Any:
        """Build a Gemini ``Content`` carrying tool results for the next round."""
        from google.genai import types

        parts = [
            types.Part.from_function_response(name=name, response={"result": payload})
            for name, payload in results
        ]
        return types.Content(role="user", parts=parts)
