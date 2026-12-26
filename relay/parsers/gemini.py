"""Parser for Gemini CLI sessions.

Storage: ~/.gemini/tmp/<project>/chats/*.json (and *.jsonl with $set patch lines)
"""

from __future__ import annotations

import json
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

AGENT_NAME = "gemini"


def default_root() -> Path:
    env = os.environ.get("RELAY_GEMINI_DIR")
    if env:
        return Path(env)
    return Path.home() / ".gemini" / "tmp"


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(parts)
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        return content["text"]
    return ""


def _load_gemini_file(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    raw_chars = len(raw_text)
    if path.suffix == ".json":
        try:
            data = json.loads(raw_text)
            if isinstance(data, dict):
                msgs = data.get("messages") if isinstance(data.get("messages"), list) else []
                return data, msgs, raw_chars
        except ValueError:
            return {}, [], raw_chars

    # JSONL format: header line + messages or {"$set": {...}} patches
    meta: dict[str, Any] = {}
    msgs: list[dict[str, Any]] = []
    for i, line in enumerate(raw_text.splitlines()):
        obj = safe_load_json_line(line)
        if not obj:
            continue
        if i == 0 and ("sessionId" in obj or "messages" in obj):
            meta = obj
            if isinstance(obj.get("messages"), list):
                msgs.extend(m for m in obj["messages"] if isinstance(m, dict))
            continue
        if "$set" in obj and isinstance(obj["$set"], dict):
            s = obj["$set"]
            if "lastUpdated" in s:
                meta["lastUpdated"] = s["lastUpdated"]
            if "messages" in s and isinstance(s["messages"], list):
                msgs = [m for m in s["messages"] if isinstance(m, dict)]
            continue
        if obj.get("type") in ("user", "gemini", "assistant", "model"):
            msgs.append(obj)
    return meta, msgs, raw_chars


def discover(limit: int = 50, root: Path | None = None) -> list[SessionRef]:
    base = root or default_root()
    if not base.exists():
        return []

    candidates: list[Path] = []
    for proj_dir in base.iterdir():
        chats_dir = proj_dir / "chats"
        if not chats_dir.is_dir():
            continue
        for f in chats_dir.iterdir():
            if f.is_file() and f.suffix in (".json", ".jsonl"):
                candidates.append(f)

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    refs: list[SessionRef] = []
    for f in candidates[:limit]:
        stat = f.stat()
        meta, msgs, _ = _load_gemini_file(f)
        if not msgs:
            continue
        session_id = str(meta.get("sessionId") or f.stem)
        project = f.parents[1].name
        title = ""
        model = ""
        for m in msgs:
            if m.get("type") == "user" and not title:
                cleaned = clean_user_text(_flatten_content(m.get("content")))
                if cleaned:
                    title = short_title(cleaned)
            elif m.get("type") in ("gemini", "assistant") and not model and m.get("model"):
                model = str(m["model"])
        updated = parse_timestamp(meta.get("lastUpdated")) or stat.st_mtime
        refs.append(
            SessionRef(
                agent=AGENT_NAME,
                session_id=session_id,
                title=title or f"{project} session",
                updated_at=updated,
                cwd="",
                path=f,
                model=model,
                message_count=len(msgs),
                raw_bytes=stat.st_size,
                extra={"project": project},
            )
        )
    return refs


def parse(ref: SessionRef) -> ParsedSession:
    session = ParsedSession(ref=ref)
    if not ref.path or not ref.path.is_file():
        return session

    _, msgs, raw_chars = _load_gemini_file(ref.path)
    session.raw_chars = raw_chars

    for m in msgs:
        mt = m.get("type")
        ts = parse_timestamp(m.get("timestamp"))
        if mt == "user":
            text = clean_user_text(_flatten_content(m.get("content")))
            if text:
                session.messages.append(Message(role="user", text=text, timestamp=ts or None))
        elif mt in ("gemini", "assistant", "model"):
            text = _flatten_content(m.get("content")).strip()
            if text:
                session.messages.append(Message(role="assistant", text=text, timestamp=ts or None))
            for tc in m.get("toolCalls") or []:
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
                if tc.get("status") == "error":
                    res = str(tc.get("resultDisplay") or tc.get("result") or "")
                    if res:
                        snippet, rc = extract_error_snippet_with_count(res)
                        session.redacted_count += rc
                        if snippet:
                            session.record_error(snippet)

    return session
