"""Parser for Claude Code CLI sessions.

Storage: ~/.claude/projects/<project-slug>/<session-id>.jsonl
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
    extract_tool_target,
    parse_args_dict,
    parse_timestamp,
    safe_load_json_line,
    short_title,
)

AGENT_NAME = "claude"


def default_root() -> Path:
    env = os.environ.get("RELAY_CLAUDE_DIR")
    if env:
        return Path(env)
    return Path.home() / ".claude" / "projects"


def _extract_claude_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def discover(limit: int = 50, root: Path | None = None) -> list[SessionRef]:
    base = root or default_root()
    if not base.exists():
        return []

    files = sorted(base.rglob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    refs: list[SessionRef] = []

    for path in files[:limit]:
        # Skip subagent logs nested inside subagents/
        if "subagents" in path.parts:
            continue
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
                    if t == "summary" and obj.get("summary"):
                        title = short_title(str(obj["summary"]))
                    if not cwd and obj.get("cwd"):
                        cwd = str(obj["cwd"])
                    if obj.get("sessionId"):
                        session_id = str(obj["sessionId"])
                    if t in ("user", "assistant"):
                        msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                        if t == "assistant" and not model and msg.get("model"):
                            model = str(msg["model"])
                        text = _extract_claude_text(msg.get("content"))
                        if t == "user":
                            text = clean_user_text(text)
                        if text:
                            msg_count += 1
                            if t == "user" and not title:
                                title = short_title(text)
        except OSError:
            continue

        if msg_count == 0 and not title:
            continue

        refs.append(
            SessionRef(
                agent=AGENT_NAME,
                session_id=session_id,
                title=title or f"claude {session_id[:8]}",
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
    with ref.path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            raw_chars += len(line)
            obj = safe_load_json_line(line)
            if not obj:
                continue
            t = obj.get("type")
            ts = parse_timestamp(obj.get("timestamp"))
            if obj.get("gitBranch") and not session.branch:
                session.branch = str(obj["gitBranch"])
            if obj.get("cwd") and not ref.cwd:
                ref.cwd = str(obj["cwd"])

            if t == "summary" and obj.get("summary"):
                session.compaction_summary = str(obj["summary"]).strip()
                continue

            if t == "user":
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                content = msg.get("content")
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "tool_result" and item.get("is_error"):
                            err = _extract_claude_text(item.get("content"))
                            if err:
                                snippet, rc = extract_error_snippet_with_count(err)
                                session.redacted_count += rc
                                if snippet:
                                    session.record_error(snippet)
                text = clean_user_text(_extract_claude_text(content))
                if text:
                    session.messages.append(Message(role="user", text=text, timestamp=ts or None))
            elif t == "assistant":
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                content = msg.get("content")
                texts: list[str] = []
                if isinstance(content, list):
                    for item in content:
                        if not isinstance(item, dict):
                            continue
                        it = item.get("type")
                        if it == "text" and isinstance(item.get("text"), str) and item["text"].strip():
                            texts.append(item["text"].strip())
                        elif it == "tool_use":
                            name = str(item.get("name") or "")
                            args = parse_args_dict(item.get("input"))
                            kind = classify_tool(name)
                            target = extract_tool_target(name, args)
                            if kind == "write" and target:
                                session.record_modified(target)
                            elif kind == "read" and target:
                                session.record_read(target)
                            elif kind == "shell" and target:
                                session.record_command(target)
                        # Skip item["type"] == "thinking" to save tokens.
                elif isinstance(content, str) and content.strip():
                    texts.append(content.strip())
                if texts:
                    session.messages.append(Message(role="assistant", text="\n\n".join(texts), timestamp=ts or None))

    session.raw_chars = raw_chars
    return session
