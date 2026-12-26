"""Parser for OpenCode sessions (SQLite opencode.db, v2 + legacy schema support).

Storage: ~/.local/share/opencode/opencode.db
"""

from __future__ import annotations

import json
import os
import sqlite3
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
    short_title,
)

AGENT_NAME = "opencode"


def default_db() -> Path:
    env = os.environ.get("RELAY_OPENCODE_DB")
    if env:
        return Path(env)
    return Path.home() / ".local" / "share" / "opencode" / "opencode.db"


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    # Read-only URI safe against live WAL databases
    uri = f"file:{db_path.as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=2.0)


def _table_names(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {r[0] for r in rows}


def _model_name(raw: Any) -> str:
    if not raw:
        return ""
    if isinstance(raw, str):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return str(obj.get("modelID") or obj.get("id") or obj.get("model") or raw)
        except ValueError:
            return raw
        return raw
    if isinstance(raw, dict):
        return str(raw.get("modelID") or raw.get("id") or raw.get("model") or "")
    return str(raw)


def discover(limit: int = 50, db_path: Path | None = None) -> list[SessionRef]:
    path = db_path or default_db()
    if not path.is_file():
        return []

    refs: list[SessionRef] = []
    try:
        conn = _connect_ro(path)
    except sqlite3.Error:
        return []

    try:
        tables = _table_names(conn)
        if "session_v2" in tables:
            rows = conn.execute(
                """
                SELECT s.id, s.title, s.directory, s.model, s.time_updated, s.time_created,
                       (SELECT count(*) FROM session_message m WHERE m.session_id = s.id AND m.type IN ('user', 'assistant'))
                FROM session_v2 s
                WHERE s.time_archived IS NULL
                ORDER BY COALESCE(s.time_updated, s.time_created) DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            for sid, title, directory, model, t_upd, t_crt, mcount in rows:
                refs.append(
                    SessionRef(
                        agent=AGENT_NAME,
                        session_id=str(sid),
                        title=short_title(str(title or f"opencode {str(sid)[:8]}")),
                        updated_at=parse_timestamp(t_upd or t_crt),
                        cwd=str(directory or ""),
                        path=path,
                        model=_model_name(model),
                        message_count=int(mcount or 0),
                    )
                )
        elif "session" in tables:
            rows = conn.execute(
                """
                SELECT id, title, directory, time_updated, time_created
                FROM session
                ORDER BY COALESCE(time_updated, time_created) DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            for sid, title, directory, t_upd, t_crt in rows:
                refs.append(
                    SessionRef(
                        agent=AGENT_NAME,
                        session_id=str(sid),
                        title=short_title(str(title or f"opencode {str(sid)[:8]}")),
                        updated_at=parse_timestamp(t_upd or t_crt),
                        cwd=str(directory or ""),
                        path=path,
                    )
                )
    except sqlite3.Error:
        return []
    finally:
        conn.close()

    return refs


def _parse_v2(conn: sqlite3.Connection, ref: SessionRef, session: ParsedSession) -> None:
    meta_row = conn.execute(
        "SELECT summary_diffs, directory, title FROM session_v2 WHERE id = ?",
        (ref.session_id,),
    ).fetchone()
    if meta_row:
        summary_diffs, directory, _ = meta_row
        if directory and not ref.cwd:
            ref.cwd = str(directory)
        if summary_diffs:
            try:
                diffs = json.loads(summary_diffs)
                if isinstance(diffs, list):
                    for d in diffs:
                        if isinstance(d, dict) and d.get("file"):
                            session.record_modified(str(d["file"]))
            except ValueError:
                pass

    rows = conn.execute(
        """
        SELECT type, time_created, data
        FROM session_message
        WHERE session_id = ?
        ORDER BY seq ASC, time_created ASC
        """,
        (ref.session_id,),
    ).fetchall()

    raw_chars = 0
    for mtype, t_crt, data_str in rows:
        if not data_str:
            continue
        raw_chars += len(data_str)
        try:
            data = json.loads(data_str)
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        ts = parse_timestamp(t_crt)

        if mtype == "user":
            text = clean_user_text(str(data.get("text") or ""))
            if text:
                session.messages.append(Message(role="user", text=text, timestamp=ts or None))
        elif mtype == "compaction":
            summary = str(data.get("summary") or "").strip()
            if summary:
                session.compaction_summary = summary
        elif mtype == "assistant":
            text_parts: list[str] = []
            for item in data.get("content") or []:
                if not isinstance(item, dict):
                    continue
                it = item.get("type")
                if it == "text":
                    txt = str(item.get("text") or "").strip()
                    if txt:
                        text_parts.append(txt)
                elif it == "tool":
                    name = str(item.get("name") or "")
                    state = item.get("state") if isinstance(item.get("state"), dict) else {}
                    args = parse_args_dict(state.get("input"))
                    kind = classify_tool(name)
                    target = extract_tool_target(name, args)
                    if kind == "write" and target:
                        session.record_modified(target)
                    elif kind == "read" and target:
                        session.record_read(target)
                    elif kind == "shell" and target:
                        session.record_command(target)
                    if state.get("status") == "error":
                        err = str(state.get("error") or state.get("content") or "")
                        if err:
                            snippet, rc = extract_error_snippet_with_count(err)
                            session.redacted_count += rc
                            if snippet:
                                session.record_error(snippet)
                # Deliberately skip item["type"] == "reasoning" to save tokens.
            if text_parts:
                session.messages.append(Message(role="assistant", text="\n\n".join(text_parts), timestamp=ts or None))

    session.raw_chars = raw_chars


def _parse_legacy(conn: sqlite3.Connection, ref: SessionRef, session: ParsedSession) -> None:
    if not {"message", "part"}.issubset(_table_names(conn)):
        return
    msgs = conn.execute(
        "SELECT id, data, time_created FROM message WHERE session_id = ? ORDER BY time_created ASC",
        (ref.session_id,),
    ).fetchall()
    raw_chars = 0
    for mid, mdata, t_crt in msgs:
        raw_chars += len(mdata or "")
        try:
            mo = json.loads(mdata or "{}")
        except ValueError:
            continue
        role = mo.get("role")
        if role not in ("user", "assistant"):
            continue
        parts = conn.execute(
            "SELECT data FROM part WHERE message_id = ? ORDER BY time_created ASC",
            (mid,),
        ).fetchall()
        texts: list[str] = []
        for (pdata,) in parts:
            raw_chars += len(pdata or "")
            try:
                po = json.loads(pdata or "{}")
            except ValueError:
                continue
            pt = po.get("type")
            if pt == "text" and po.get("text"):
                texts.append(str(po["text"]))
            elif pt == "tool":
                name = str(po.get("tool") or "")
                state = po.get("state") if isinstance(po.get("state"), dict) else {}
                args = parse_args_dict(state.get("input"))
                kind = classify_tool(name)
                target = extract_tool_target(name, args)
                if kind == "write" and target:
                    session.record_modified(target)
                elif kind == "read" and target:
                    session.record_read(target)
                elif kind == "shell" and target:
                    session.record_command(target)
        joined = "\n\n".join(t.strip() for t in texts if t.strip())
        if role == "user":
            joined = clean_user_text(joined)
        if joined:
            session.messages.append(Message(role=role, text=joined, timestamp=parse_timestamp(t_crt) or None))
    session.raw_chars = raw_chars


def parse(ref: SessionRef) -> ParsedSession:
    session = ParsedSession(ref=ref)
    if not ref.path or not ref.path.is_file():
        return session

    try:
        conn = _connect_ro(ref.path)
    except sqlite3.Error:
        return session

    try:
        tables = _table_names(conn)
        if "session_v2" in tables:
            _parse_v2(conn, ref, session)
        else:
            _parse_legacy(conn, ref, session)
    except sqlite3.Error:
        pass
    finally:
        conn.close()

    return session
