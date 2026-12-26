"""Minimal zero-dependency stdio MCP server for relay.

Exposes three compact tools to any MCP-compatible CLI agent (agy, opencode,
codex, claude, gemini):
  - list_sessions        List recent local CLI agent sessions
  - get_latest_context   Return compact handoff for the latest session
  - get_session_context  Return compact handoff for a specific session ID prefix
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .compact import DEFAULT_BUDGET_TOKENS, compact_session
from .models import SessionRef
from .parsers import AGENT_ORDER, discover_sessions, parse_session
from .redact import redact_secrets

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_sessions",
        "description": (
            "List recent local CLI coding agent sessions across agy, opencode, codex, claude, and gemini. "
            "Returns compact metadata (session_id prefix, agent, age, project, title)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent": {
                    "type": "string",
                    "enum": list(AGENT_ORDER),
                    "description": "Optional agent filter.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "default": 15,
                    "description": "Max sessions to return (default: 15).",
                },
                "query": {
                    "type": "string",
                    "description": "Optional substring filter on title, project, or cwd.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional directory path to filter matching sessions.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_latest_context",
        "description": (
            "Get a compact, secret-redacted handoff summary of the most recent local CLI agent session "
            "(optionally filtered by agent) within a strict token budget. Works even if that agent ran out of tokens."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent": {
                    "type": "string",
                    "enum": list(AGENT_ORDER),
                    "description": "Optional source agent (e.g. 'opencode', 'codex', 'agy', 'claude', 'gemini').",
                },
                "budget": {
                    "type": "integer",
                    "minimum": 200,
                    "maximum": 4000,
                    "default": DEFAULT_BUDGET_TOKENS,
                    "description": f"Target max tokens (default: {DEFAULT_BUDGET_TOKENS}).",
                },
                "format": {
                    "type": "string",
                    "enum": ["md", "xml", "raw"],
                    "default": "md",
                    "description": "Output format (default: md).",
                },
                "include_git": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include compact git branch/status summary when safe (default: true).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_session_context",
        "description": (
            "Get a compact, secret-redacted handoff summary for a specific local CLI agent session ID (or ID prefix)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "Session ID or unique prefix (from list_sessions).",
                },
                "agent": {
                    "type": "string",
                    "enum": list(AGENT_ORDER),
                    "description": "Optional agent filter.",
                },
                "budget": {
                    "type": "integer",
                    "minimum": 200,
                    "maximum": 4000,
                    "default": DEFAULT_BUDGET_TOKENS,
                    "description": f"Target max tokens (default: {DEFAULT_BUDGET_TOKENS}).",
                },
                "format": {
                    "type": "string",
                    "enum": ["md", "xml", "raw"],
                    "default": "md",
                    "description": "Output format (default: md).",
                },
                "include_git": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include compact git branch/status summary when safe (default: true).",
                },
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
]


def _format_age(epoch: float) -> str:
    if not epoch:
        return "?"
    delta = max(0, int(time.time() - epoch))
    if delta < 60:
        return f"{delta}s"
    if delta < 3600:
        return f"{delta // 60}m"
    if delta < 86400:
        return f"{delta // 3600}h"
    if delta < 86400 * 30:
        return f"{delta // 86400}d"
    return f"{delta // (86400 * 30)}mo"


def _find_by_id(sessions: list[SessionRef], target: str) -> SessionRef | None:
    t = target.strip().lower()
    if not t:
        return None
    for s in sessions:
        if s.session_id.lower() == t:
            return s
    for s in sessions:
        if s.session_id.lower().startswith(t) or t in s.session_id.lower():
            return s
    return None


def _render_handoff(ref: SessionRef, args: dict[str, Any]) -> str:
    budget = int(args.get("budget", DEFAULT_BUDGET_TOKENS))
    budget = max(200, min(4000, budget))
    fmt = str(args.get("format", "md"))
    if fmt not in ("md", "xml", "raw"):
        fmt = "md"
    include_git = bool(args.get("include_git", True))

    parsed = parse_session(ref)
    res = compact_session(
        parsed,
        budget_tokens=budget,
        fmt=fmt,
        include_git=include_git,
        redact=True,
    )
    footer = f"\n\n<!-- relay: {res.raw_tokens:,} -> {res.out_tokens:,} tokens ({res.saved_pct:.1f}% saved) -->"
    if res.redacted_count:
        footer = f"\n\n<!-- relay: {res.raw_tokens:,} -> {res.out_tokens:,} tokens ({res.saved_pct:.1f}% saved, {res.redacted_count} secret(s) redacted) -->"
    return res.text + footer


def _call_tool(name: str, args: dict[str, Any]) -> tuple[str, bool]:
    agent = args.get("agent")
    agents = [str(agent)] if agent in AGENT_ORDER else None

    if name == "list_sessions":
        limit = max(1, min(50, int(args.get("limit", 15))))
        query = str(args.get("query") or "")
        cwd_raw = str(args.get("cwd") or "").strip()
        cwd_filter = Path(cwd_raw) if cwd_raw else None
        sessions = discover_sessions(agents=agents, limit=limit, cwd_filter=cwd_filter, query=query)
        if not sessions:
            return "No matching CLI agent sessions found.", False
        lines = []
        for s in sessions:
            proj, _ = redact_secrets(s.project_name or "-")
            title, _ = redact_secrets(s.title)
            lines.append(f"- `{s.session_id[:10]}` [{s.agent}] ({_format_age(s.updated_at)}, {proj}) {title}")
        return "\n".join(lines), False

    if name == "get_latest_context":
        sessions = discover_sessions(agents=agents, limit=1)
        if not sessions:
            msg = f"No sessions found for agent '{agent}'." if agent else "No CLI agent sessions found."
            return msg, True
        return _render_handoff(sessions[0], args), False

    if name == "get_session_context":
        sid = str(args.get("session_id") or "").strip()
        if not sid:
            return "session_id is required.", True
        sessions = discover_sessions(agents=agents, limit=200)
        found = _find_by_id(sessions, sid)
        if not found:
            return f"Session not found: {sid}", True
        return _render_handoff(found, args), False

    return f"Unknown tool: {name}", True


def _handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") if isinstance(req.get("params"), dict) else {}

    # Notifications have no id and expect no response.
    if req_id is None:
        return None

    if method == "initialize":
        client_ver = params.get("protocolVersion")
        proto = client_ver if isinstance(client_ver, str) and client_ver else PROTOCOL_VERSION
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "relay-mcp", "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            text, is_error = _call_tool(name, args)
        except Exception as exc:
            text, is_error = f"relay-mcp error: {exc}", True
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": text}],
                "isError": is_error,
            },
        }

    if method in ("resources/list", "prompts/list"):
        key = "resources" if method == "resources/list" else "prompts"
        return {"jsonrpc": "2.0", "id": req_id, "result": {key: []}}

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_message() -> tuple[dict[str, Any] | None, str]:
    """Read one JSON-RPC message (supports newline JSON and Content-Length framing)."""
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None, "newline"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            try:
                length = int(stripped.split(b":", 1)[1].strip())
            except ValueError:
                continue
            # Consume remaining headers until blank line
            while True:
                hdr = sys.stdin.buffer.readline()
                if not hdr or hdr.strip() == b"":
                    break
            body = sys.stdin.buffer.read(length)
            if not body:
                return None, "framed"
            try:
                obj = json.loads(body.decode("utf-8"))
                return (obj if isinstance(obj, dict) else None), "framed"
            except (UnicodeDecodeError, ValueError):
                continue
        try:
            obj = json.loads(stripped.decode("utf-8"))
            return (obj if isinstance(obj, dict) else None), "newline"
        except (UnicodeDecodeError, ValueError):
            continue


def _write_message(msg: dict[str, Any], framing: str) -> None:
    payload = json.dumps(msg, separators=(",", ":")).encode("utf-8")
    if framing == "framed":
        header = f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
        sys.stdout.buffer.write(header + payload)
    else:
        sys.stdout.buffer.write(payload + b"\n")
    sys.stdout.buffer.flush()


def serve() -> int:
    while True:
        req, framing = _read_message()
        if req is None:
            break
        resp = _handle_request(req)
        if resp is not None:
            _write_message(resp, framing)
    return 0
