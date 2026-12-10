"""Tests for Gemini native tool schema conversion and per-call cost estimation."""

from types import SimpleNamespace

from agent.audit import format_event
from agent.llm import (
    estimate_cost_usd,
    extract_usage,
    lookup_model_pricing,
    to_gemini_tool_declarations,
)
from agent.tools import TOOL_SCHEMAS


def test_lookup_model_pricing_prefix_order():
    lite = lookup_model_pricing("gemini-2.5-flash-lite-preview-06-17")
    flash = lookup_model_pricing("models/gemini-2.5-flash")
    g35_lite = lookup_model_pricing("gemini/gemini-3.5-flash-lite")
    g31_lite = lookup_model_pricing("gemini-3.1-flash-lite")
    g38_flash = lookup_model_pricing("gemini-3.8-flash")
    unknown = lookup_model_pricing("some-unknown-model")
    assert lite is not None and lite["input"] == 0.10
    assert flash is not None and flash["input"] == 0.30
    assert g35_lite is not None and g35_lite["input"] == 0.30 and g35_lite["output"] == 2.50
    assert g31_lite is not None and g31_lite["input"] == 0.25 and g31_lite["output"] == 1.50
    assert g38_flash is not None and g38_flash["input"] == 0.75
    assert unknown is None


def test_estimate_cost_usd_with_cached_tokens():
    # gemini-2.5-flash: input $0.30/1M, cached $0.075/1M, output $2.50/1M
    usage = estimate_cost_usd(
        "gemini-2.5-flash",
        input_tokens=1_000_000,
        output_tokens=100_000,
        cached_tokens=500_000,
    )
    assert usage["pricing_known"] is True
    assert usage["total_tokens"] == 1_100_000
    # 500k * 0.30/1M + 500k * 0.075/1M = 0.15 + 0.0375 = 0.1875
    assert usage["input_cost_usd"] == 0.1875
    # 100k * 2.50/1M = 0.25
    assert usage["output_cost_usd"] == 0.25
    assert usage["cost_usd"] == 0.4375


def test_estimate_cost_usd_unknown_model_is_safe():
    usage = estimate_cost_usd("custom-local-llm", input_tokens=500, output_tokens=100)
    assert usage["pricing_known"] is False
    assert usage["cost_usd"] == 0.0
    assert usage["total_tokens"] == 600


def test_extract_usage_includes_thoughts_as_billable_output():
    fake_resp = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=1000,
            candidates_token_count=200,
            thoughts_token_count=300,
            cached_content_token_count=0,
        )
    )
    usage = extract_usage(fake_resp, "gemini-2.5-flash", latency_ms=420, call_type="generate_with_tools")
    assert usage["input_tokens"] == 1000
    assert usage["output_tokens"] == 500  # 200 candidates + 300 thoughts
    assert usage["thoughts_tokens"] == 300
    assert usage["latency_ms"] == 420
    assert usage["call_type"] == "generate_with_tools"
    assert usage["cost_usd"] > 0


def test_to_gemini_tool_declarations_converts_all_tool_schemas():
    decls = to_gemini_tool_declarations(TOOL_SCHEMAS)
    by_name = {d["name"]: d for d in decls}
    assert "create_reminder" in by_name
    assert "log_task" in by_name
    assert "answer_from_docs" in by_name
    assert "healthcheck" in by_name

    rem_schema = by_name["create_reminder"]["parameters_json_schema"]
    assert rem_schema["required"] == ["title"]
    assert rem_schema["properties"]["due"]["type"] == "string"

    hc_schema = by_name["healthcheck"]["parameters_json_schema"]
    assert hc_schema["properties"]["urls"]["type"] == "array"
    assert "required" not in hc_schema


def test_audit_format_event_includes_cost_and_tokens():
    line = format_event(
        "llm_call",
        {
            "user": "U1",
            "model": "gemini-2.5-flash",
            "total_tokens": 1500,
            "cost_usd": 0.00125,
        },
    )
    assert "model=gemini-2.5-flash" in line
    assert "tokens=1500" in line
    assert "cost=$0.001250" in line
