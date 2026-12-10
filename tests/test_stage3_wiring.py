"""Tests for Stage 3: actor resolver, memory rolling compaction, and app registry wiring."""

from __future__ import annotations

import app as app_mod
from agent.actor import load_actors_config, resolve_actor_for_event
from agent.memory import ThreadMemory
from config import Settings


def test_resolve_actor_for_event_priority_and_yaml(tmp_path):
    actors_file = tmp_path / "actors.yaml"
    actors_file.write_text(
        """
users:
  U_OUTLET_1:
    role: outlet
    tenant_id: OUT-101
channels:
  C_CUSTOMER:
    role: customer
    tenant_id: CUST-9
""",
        encoding="utf-8",
    )
    cfg = load_actors_config(str(actors_file))
    settings = Settings(
        devops_channel_id="C_DEVOPS",
        default_actor_role="admin_ho",
        approvals_db_path=str(tmp_path / "a.db"),
    )

    # 1. Explicit user mapping wins over channel
    a_user = resolve_actor_for_event("U_OUTLET_1", "C_DEVOPS", settings, actors_config=cfg)
    assert a_user.role == "outlet"
    assert a_user.tenant_id == "OUT-101"

    # 2. Explicit channel mapping
    a_chan = resolve_actor_for_event("U_RANDOM", "C_CUSTOMER", settings, actors_config=cfg)
    assert a_chan.role == "customer"
    assert a_chan.tenant_id == "CUST-9"

    # 3. DevOps channel in settings
    a_devops = resolve_actor_for_event("U_DEV", "C_DEVOPS", settings, actors_config=cfg)
    assert a_devops.role == "admin_devops"

    # 4. Default role fallback
    a_def = resolve_actor_for_event("U_HO", "C_GENERAL", settings, actors_config=cfg)
    assert a_def.role == "admin_ho"


def test_thread_memory_rolling_summary_and_char_budget():
    mem = ThreadMemory(max_turns=2, max_context_chars=300)
    mem.add_turn("th-1", "user", "First question about outlet sync")
    mem.add_turn("th-1", "assistant", "First answer about sync")
    mem.add_turn("th-1", "user", "Second question about order 123")
    mem.add_turn("th-1", "assistant", "Second answer about order 123")
    # Evicts oldest turn into rolling summary
    mem.add_turn("th-1", "user", "Third question " + ("x" * 200))
    mem.add_turn("th-1", "assistant", "Third answer")

    ctx = mem.get_context("th-1")
    assert len(ctx) <= 300
    assert "Third answer" in ctx

    # With larger budget, rolling summary is included
    mem_big = ThreadMemory(max_turns=1, max_context_chars=2000)
    mem_big.add_turn("th-2", "user", "Earlier topic A")
    mem_big.add_turn("th-2", "assistant", "Earlier reply A")
    mem_big.add_turn("th-2", "user", "Latest topic B")
    ctx_big = mem_big.get_context("th-2")
    assert "Earlier thread summary:" in ctx_big
    assert "Earlier topic A" in ctx_big
    assert "Latest topic B" in ctx_big


def test_build_tool_registry_handles_missing_and_invalid_mcp_gracefully(tmp_path, capsys):
    # Missing file -> clean registry
    settings_missing = Settings(
        mcp_servers_path=str(tmp_path / "does_not_exist.yaml"),
        approvals_db_path=str(tmp_path / "a.db"),
    )
    reg = app_mod.build_tool_registry(settings_missing)
    assert "discover_tools" in reg.core_names

    # Malformed YAML -> logs warning, returns clean registry instead of crashing
    bad_yaml = tmp_path / "mcp_servers.yaml"
    bad_yaml.write_text("- not a mapping\n", encoding="utf-8")
    settings_bad = Settings(
        mcp_servers_path=str(bad_yaml),
        approvals_db_path=str(tmp_path / "a.db"),
    )
    reg_bad = app_mod.build_tool_registry(settings_bad)
    assert "discover_tools" in reg_bad.core_names
    err = capsys.readouterr().err
    assert "WARNING: failed to load MCP servers" in err
