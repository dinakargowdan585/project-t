"""Parser for Antigravity CLI (agy) sessions.

Storage: ~/.gemini/antigravity-cli/brain/<conversation-id>/.system_generated/logs/transcript.jsonl
"""

from __future__ import annotations

import os
from pathlib import Path

from ..models import Message, ParsedSession, SessionRef
from ._util import (
    classify_tool,
    clean_user_text,
    extract_error_snippet_with_count,
    extract_tool_target,
    looks_like_failure,
    parse_args_dict,
    parse_timestamp,
    safe_load_json_line,
    short_title,
    unquote_arg,
)

AGENT_NAME = "agy"


def default_root() -> Path:
    env = os.environ.get("RELAY_AGY_DIR")
    if env:
        return Path(env)
    return Path.home() / ".gemini" / "antigravity-cli" / "brain"


def discover(limit: int = 50, root: Path | None = None) -> list[SessionRef]:
    base = root or default_root()
    if not base.exists():
        return []

    candidates: list[Path] = []
    for conv_dir in base.iterdir():
        if not conv_dir.is_dir():
            continue
        tp = conv_dir / ".system_generated" / "logs" / "transcript.jsonl"
        if tp.is_file():
            candidates.append(tp)

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    refs: list[SessionRef] = []
    for tp in candidates[:limit]:
        stat = tp.stat()
        conv_id = tp.parents[2].name
        title = ""
        model = ""
        msg_count = 0
        cwd = ""
        try:
            with tp.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    obj = safe_load_json_line(line)
                    if not obj:
                        continue
                    t = obj.get("type")
                    if t == "USER_INPUT":
                        msg_count += 1
                        if not title:
                            cleaned = clean_user_text(str(obj.get("content") or ""))
                            if cleaned:
                                title = short_title(cleaned)
                    elif t == "PLANNER_RESPONSE":
                        if not model and obj.get("model"):
                            model = str(obj["model"])
                        if obj.get("content"):
                            msg_count += 1
                        for tc in obj.get("tool_calls") or []:
                            if not cwd and isinstance(tc, dict):
                                args = parse_args_dict(tc.get("args"))
                                p = args.get("Path") or args.get("CommandLine") or ""
                                if isinstance(p, str):
                                    p = unquote_arg(p)
                                if isinstance(p, str) and p.startswith("/"):
                                    candidate = Path(p.split()[0].strip("'\""))
                                    if candidate.exists():
                                        cwd = str(candidate if candidate.is_dir() else candidate.parent)
        except OSError:
            continue

        refs.append(
            SessionRef(
                agent=AGENT_NAME,
                session_id=conv_id,
                title=title or f"agy session {conv_id[:8]}",
                updated_at=stat.st_mtime,
                cwd=cwd,
                path=tp,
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
    with ref.path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            raw_chars += len(line)
            obj = safe_load_json_line(line)
            if not obj:
                continue
            t = obj.get("type")
            ts = parse_timestamp(obj.get("created_at"))
            if t == "USER_INPUT":
                text = clean_user_text(str(obj.get("content") or ""))
                if text:
                    session.messages.append(Message(role="user", text=text, timestamp=ts or None))
            elif t == "PLANNER_RESPONSE":
                content = obj.get("content")
                if isinstance(content, str) and content.strip():
                    session.messages.append(Message(role="assistant", text=content.strip(), timestamp=ts or None))
                for tc in obj.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    name = str(tc.get("name") or "")
                    args = parse_args_dict(tc.get("args"))
                    kind = classify_tool(name)
                    target = extract_tool_target(name, args)
                    if kind == "write" and target:
                        session.record_modified(target)
                    elif kind == "read" and target:
                        session.record_read(target)
                    elif kind == "shell" and target:
                        session.record_command(target)
            elif t == "GENERIC":
                exit_code = obj.get("exit_code")
                status = str(obj.get("status") or "").lower()
                content = str(obj.get("content") or "")
                if (exit_code is not None and exit_code != 0) or status in ("error", "failed") or looks_like_failure(content):
                    snippet, rc = extract_error_snippet_with_count(content)
                    session.redacted_count += rc
                    if snippet:
                        session.record_error(snippet)

    session.raw_chars = raw_chars
    return session
