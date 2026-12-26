"""Parser for OpenAI Codex CLI sessions.

Storage: ~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl
Optional titles: ~/.codex/session_index.jsonl
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..models import Message, ParsedSession, SessionRef
from ._util import (
    classify_tool,
    clean_user_text,
    extract_error_snippet_with_count,
    extract_paths_from_patch,
    extract_tool_target,
    looks_like_failure,
    parse_args_dict,
    parse_timestamp,
    safe_load_json_line,
    short_title,
)

AGENT_NAME = "codex"


def default_root() -> Path:
    env = os.environ.get("RELAY_CODEX_DIR")
    if env:
        return Path(env)
    return Path.home() / ".codex"


def _load_index(codex_root: Path) -> dict[str, str]:
    idx_path = codex_root / "session_index.jsonl"
    names: dict[str, str] = {}
    if not idx_path.is_file():
        return names
    try:
        with idx_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                obj = safe_load_json_line(line)
                if obj and obj.get("id") and obj.get("thread_name"):
                    names[str(obj["id"])] = str(obj["thread_name"])
    except OSError:
        pass
    return names


def _extract_msg_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("input_text", "output_text", "text"):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def discover(limit: int = 50, root: Path | None = None) -> list[SessionRef]:
    codex_root = root or default_root()
    sessions_dir = codex_root / "sessions"
    if not sessions_dir.exists():
        return []

    index = _load_index(codex_root)
    files = sorted(sessions_dir.rglob("rollout-*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    refs: list[SessionRef] = []

    for path in files[:limit]:
        stat = path.stat()
        session_id = path.stem
        cwd = ""
        model = ""
        title = ""
        msg_count = 0
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    obj = safe_load_json_line(line)
                    if not obj:
                        continue
                    t = obj.get("type")
                    payload = obj.get("payload")
                    if not isinstance(payload, dict):
                        continue
                    if t == "session_meta":
                        session_id = str(payload.get("id") or payload.get("session_id") or session_id)
                        cwd = str(payload.get("cwd") or cwd)
                    elif t == "turn_context" and not model and payload.get("model"):
                        model = str(payload["model"])
                    elif t == "response_item" and payload.get("type") == "message":
                        role = payload.get("role")
                        if role in ("user", "assistant"):
                            msg_count += 1
                            if role == "user" and not title:
                                cleaned = clean_user_text(_extract_msg_text(payload.get("content")))
                                if cleaned:
                                    title = short_title(cleaned)
        except OSError:
            continue

        friendly = index.get(session_id) or title or f"codex {session_id[:8]}"
        refs.append(
            SessionRef(
                agent=AGENT_NAME,
                session_id=session_id,
                title=friendly,
                updated_at=stat.st_mtime,
                cwd=cwd,
                path=path,
                model=model,
                message_count=msg_count,
                raw_bytes=stat.st_size,
            )
        )
    return refs


def parse(ref: SessionRef) -> ParsedSession:
    session = ParsedSession(ref=ref)
    if not ref.path or not ref.path.is_file():
        return session

    raw_chars = 0
    last_task_msg = ""
    with ref.path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            raw_chars += len(line)
            obj = safe_load_json_line(line)
            if not obj:
                continue
            t = obj.get("type")
            payload = obj.get("payload")
            if not isinstance(payload, dict):
                continue
            ts = parse_timestamp(obj.get("timestamp"))

            if t == "session_meta":
                git = payload.get("git")
                if isinstance(git, dict) and git.get("branch"):
                    session.branch = str(git["branch"])
                if not ref.cwd and payload.get("cwd"):
                    ref.cwd = str(payload["cwd"])
            elif t == "response_item":
                pt = payload.get("type")
                if pt == "message":
                    role = payload.get("role")
                    if role == "user":
                        text = clean_user_text(_extract_msg_text(payload.get("content")))
                        if text:
                            session.messages.append(Message(role="user", text=text, timestamp=ts or None))
                    elif role == "assistant":
                        text = _extract_msg_text(payload.get("content")).strip()
                        if text:
                            session.messages.append(Message(role="assistant", text=text, timestamp=ts or None))
                elif pt == "function_call":
                    name = str(payload.get("name") or "")
                    args = parse_args_dict(payload.get("arguments"))
                    kind = classify_tool(name)
                    target = extract_tool_target(name, args)
                    if kind == "shell" and target:
                        session.record_command(target)
                    elif kind == "write" and target:
                        session.record_modified(target)
                    elif kind == "read" and target:
                        session.record_read(target)
                elif pt == "custom_tool_call":
                    name = str(payload.get("name") or "")
                    inp = payload.get("input")
                    if name == "apply_patch" and isinstance(inp, str):
                        for p in extract_paths_from_patch(inp):
                            session.record_modified(p)
                    else:
                        args = parse_args_dict(inp)
                        target = extract_tool_target(name, args)
                        if target and classify_tool(name) == "write":
                            session.record_modified(target)
                elif pt in ("function_call_output", "custom_tool_call_output"):
                    out = payload.get("output")
                    out_text = out if isinstance(out, str) else _extract_msg_text(out)
                    if looks_like_failure(out_text):
                        snippet, rc = extract_error_snippet_with_count(out_text)
                        session.redacted_count += rc
                        if snippet:
                            session.record_error(snippet)
            elif t == "event_msg":
                pt = payload.get("type")
                if pt == "task_complete":
                    if payload.get("error"):
                        snippet, rc = extract_error_snippet_with_count(str(payload["error"]))
                        session.redacted_count += rc
                        if snippet:
                            session.record_error(snippet)
                    lam = payload.get("last_agent_message")
                    if isinstance(lam, str) and lam.strip():
                        last_task_msg = lam.strip()

    # Fall back to last_agent_message if no assistant messages were captured
    if last_task_msg and (not session.messages or session.messages[-1].role != "assistant"):
        session.messages.append(Message(role="assistant", text=last_task_msg))

    session.raw_chars = raw_chars
    return session
