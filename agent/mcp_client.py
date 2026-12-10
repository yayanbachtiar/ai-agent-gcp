"""MCP Client Manager for registering external MCP server tools into ToolRegistry.

Loads server definitions from ``mcp_servers.yaml`` (when present), connects to
configured stdio / SSE / Streamable-HTTP MCP servers using the ``mcp`` Python SDK
(lazy-imported), and registers their tools into :class:`agent.tool_registry.ToolRegistry`
with role-based access control and lazy discovery.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import yaml

from .tool_registry import ToolRegistry

DEFAULT_MCP_CONFIG_PATH = "mcp_servers.yaml"


class MCPUnavailableError(RuntimeError):
    """Raised when the optional ``mcp`` client package is not installed."""


def load_mcp_server_configs(path: str = DEFAULT_MCP_CONFIG_PATH) -> dict[str, dict[str, Any]]:
    """Load enabled MCP server configs from *path*, or {} if file is absent."""
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"MCP config {path!r} must be a YAML mapping")
    servers = data.get("servers", {})
    if not isinstance(servers, dict):
        raise ValueError(f"MCP config {path!r}: 'servers' must be a mapping")
    out: dict[str, dict[str, Any]] = {}
    for name, cfg in servers.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"MCP config {path!r}: server {name!r} must be a mapping")
        if cfg.get("enabled", True) is False:
            continue
        out[str(name).strip()] = dict(cfg)
    return out


def mcp_tool_to_schema(server_name: str, tool_obj: Any) -> dict[str, Any]:
    """Convert an MCP Tool object (or dict) into a compact ToolRegistry schema."""
    if isinstance(tool_obj, dict):
        raw_name = str(tool_obj.get("name", ""))
        description = str(tool_obj.get("description") or "").strip()
        input_schema = tool_obj.get("inputSchema") or {}
    else:
        raw_name = str(getattr(tool_obj, "name", ""))
        description = str(getattr(tool_obj, "description", "") or "").strip()
        input_schema = getattr(tool_obj, "inputSchema", None) or {}

    props = input_schema.get("properties") if isinstance(input_schema, dict) else {}
    args: dict[str, str] = {}
    if isinstance(props, dict):
        for k, v in props.items():
            if isinstance(v, dict):
                desc = str(v.get("description") or v.get("type") or "value").strip()
            else:
                desc = "value"
            args[str(k)] = desc[:140]

    safe_server = server_name.replace("-", "_")
    safe_tool = raw_name.replace("-", "_")
    return {
        "name": f"mcp_{safe_server}_{safe_tool}",
        "description": f"[MCP:{server_name}] {description}".strip()[:240],
        "args": args,
    }


def _extract_mcp_result(result: Any) -> dict[str, Any]:
    """Normalize an MCP CallToolResult into a JSON-serializable dict."""
    if isinstance(result, dict):
        return result
    is_error = bool(getattr(result, "isError", False))
    content = getattr(result, "content", None) or []
    texts: list[str] = []
    for item in content:
        text = getattr(item, "text", None)
        if text is None and isinstance(item, dict):
            text = item.get("text")
        if text is not None:
            texts.append(str(text))
    joined = "\n".join(texts).strip()
    if joined:
        try:
            parsed = json.loads(joined)
            if isinstance(parsed, dict):
                return parsed
            return {"result": parsed, "is_error": is_error}
        except (json.JSONDecodeError, TypeError):
            pass
    return {"text": joined, "is_error": is_error}


async def _with_mcp_session(cfg: dict[str, Any], fn):
    """Open an MCP ClientSession for *cfg* and await ``fn(session)``."""
    try:
        from mcp import ClientSession
    except ImportError as exc:
        raise MCPUnavailableError(
            "mcp package is required for MCPClientManager (pip install mcp)"
        ) from exc

    transport = str(cfg.get("transport", "stdio")).strip().lower()
    if transport == "stdio":
        from mcp.client.stdio import StdioServerParameters, stdio_client

        command = str(cfg.get("command") or "").strip()
        if not command:
            raise ValueError("stdio MCP server requires 'command'")
        params = StdioServerParameters(
            command=command,
            args=[str(a) for a in (cfg.get("args") or [])],
            env={str(k): str(v) for k, v in (cfg.get("env") or {}).items()} or None,
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await fn(session)

    if transport == "sse":
        from mcp.client.sse import sse_client

        url = str(cfg.get("url") or "").strip()
        if not url:
            raise ValueError("sse MCP server requires 'url'")
        async with sse_client(url, headers=cfg.get("headers") or None) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await fn(session)

    if transport in {"streamable_http", "http"}:
        from mcp.client.streamable_http import streamablehttp_client

        url = str(cfg.get("url") or "").strip()
        if not url:
            raise ValueError("streamable_http MCP server requires 'url'")
        async with streamablehttp_client(url, headers=cfg.get("headers") or None) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await fn(session)

    raise ValueError(f"unsupported MCP transport {transport!r}")


def _run_sync(coro):
    """Run *coro* synchronously even if called from a worker thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # If an event loop is already running in this thread, run in a new thread.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class MCPClientManager:
    """Connects to configured MCP servers and registers their tools into ToolRegistry."""

    def __init__(self, configs: dict[str, dict[str, Any]] | None = None):
        self.configs = dict(configs or {})

    @classmethod
    def from_yaml(cls, path: str = DEFAULT_MCP_CONFIG_PATH) -> "MCPClientManager":
        return cls(load_mcp_server_configs(path))

    def list_server_tools(self, server_name: str, cfg: dict[str, Any]) -> list[Any]:
        async def _list(session):
            res = await session.list_tools()
            return list(getattr(res, "tools", None) or [])

        return _run_sync(_with_mcp_session(cfg, _list))

    def call_server_tool(
        self,
        server_name: str,
        cfg: dict[str, Any],
        raw_tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        async def _call(session):
            res = await session.call_tool(raw_tool_name, arguments=arguments)
            return _extract_mcp_result(res)

        return _run_sync(_with_mcp_session(cfg, _call))

    def register_into_registry(self, registry: ToolRegistry) -> list[str]:
        """Discover tools from all configured servers and register into *registry*."""
        registered: list[str] = []
        for server_name, cfg in self.configs.items():
            tools = self.list_server_tools(server_name, cfg)
            roles_raw = cfg.get("allowed_roles")
            allowed_roles = set(roles_raw) if isinstance(roles_raw, list) else None
            is_core = bool(cfg.get("core", False))
            for tool_obj in tools:
                raw_name = (
                    tool_obj.get("name")
                    if isinstance(tool_obj, dict)
                    else getattr(tool_obj, "name", "")
                )
                if not raw_name:
                    continue
                schema = mcp_tool_to_schema(server_name, tool_obj)

                def _make_handler(s_name: str, s_cfg: dict[str, Any], t_name: str):
                    def _handler(args: dict[str, Any]) -> dict[str, Any]:
                        return self.call_server_tool(s_name, s_cfg, t_name, args)
                    return _handler

                registry.register_external_tool(
                    schema,
                    _make_handler(server_name, cfg, str(raw_name)),
                    core=is_core,
                    allowed_roles=allowed_roles,
                )
                registered.append(schema["name"])
        return registered
