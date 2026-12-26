"""Shared helpers for parsing agent session logs."""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

from ..redact import redact_secrets

_ISO_RE = re.compile(r"Z$")

# XML/envelope tags that CLI agents inject around user prompts.
_USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL | re.IGNORECASE)
_STRIP_BLOCKS = [
    re.compile(r"<ADDITIONAL_METADATA>.*?</ADDITIONAL_METADATA>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<USER_SETTINGS_CHANGE>.*?</USER_SETTINGS_CHANGE>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<environment_context>.*?</environment_context>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<permissions[^>]*>.*?</permissions[^>]*>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<collaboration_mode>.*?</collaboration_mode>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<skills_instructions>.*?</skills_instructions>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<app-context>.*?</app-context>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<INSTRUCTIONS>.*?</INSTRUCTIONS>", re.DOTALL),
    re.compile(r"<turn_aborted>.*?</turn_aborted>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<ide_opened_file>.*?</ide_opened_file>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<ide_selection>.*?</ide_selection>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<local-command-caveat>.*?</local-command-caveat>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<command-name>.*?</command-name>", re.DOTALL | re.IGNORECASE),
]

_PATCH_FILE_RE = re.compile(r"^\*\*\* (?:Add|Update|Delete) File:\s*(.+)$", re.MULTILINE)
_PATCH_MOVE_RE = re.compile(r"^\*\*\* Move to:\s*(.+)$", re.MULTILINE)

_BOILERPLATE_PREFIXES = (
    "# AGENTS.md instructions",
    "<environment_context>",
    "<permissions",
    "You are Codex",
    "<INSTRUCTIONS>",
)

_READ_TOOLS = {
    "read", "read_file", "view_file", "Read", "cat", "open_file",
    "list_dir", "grep", "grep_search", "glob", "Glob", "Grep", "LS",
}
_WRITE_TOOLS = {
    "edit", "edit_file", "write", "write_file", "Write", "Edit", "MultiEdit",
    "NotebookEdit", "apply_patch", "replace_file_content", "multi_replace_file_content",
    "write_to_file", "patch", "create_file", "delete_file",
}
_SHELL_TOOLS = {
    "shell", "bash", "Bash", "run_command", "exec_command", "terminal", "execute",
}


def parse_timestamp(val: Any) -> float:
    """Convert ISO-8601 string or epoch (s or ms) to epoch seconds."""
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        # Heuristic: milliseconds if > 1e11
        return float(val) / 1000.0 if val > 1e11 else float(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return 0.0
        try:
            num = float(s)
            return num / 1000.0 if num > 1e11 else num
        except ValueError:
            pass
        try:
            s_norm = _ISO_RE.sub("+00:00", s)
            return datetime.fromisoformat(s_norm).timestamp()
        except ValueError:
            return 0.0
    return 0.0


def clean_user_text(text: str) -> str:
    """Strip agent-injected XML/system wrappers from user messages."""
    if not text:
        return ""
    m = _USER_REQ_RE.search(text)
    if m:
        text = m.group(1)
    for pat in _STRIP_BLOCKS:
        text = pat.sub("", text)
    text = text.strip()
    if not text:
        return ""
    for prefix in _BOILERPLATE_PREFIXES:
        if text.startswith(prefix) and len(text) > 300:
            return ""
    # Skip pure slash-command noise like empty stubs
    if text.startswith("<local-command-stdout>") and len(text) > 400:
        return ""
    return text


def short_title(text: str, limit: int = 80) -> str:
    """Create a single-line redacted title from text."""
    text, _ = redact_secrets(text)
    line = " ".join(text.strip().splitlines()).strip()
    line = re.sub(r"\s+", " ", line)
    if len(line) > limit:
        return line[: limit - 3].rstrip() + "..."
    return line


def extract_error_snippet(text: str, max_lines: int = 6, max_chars: int = 400) -> str:
    """Keep the most diagnostic lines from an error output (redacted before slicing)."""
    snippet, _ = extract_error_snippet_with_count(text, max_lines=max_lines, max_chars=max_chars)
    return snippet


def extract_error_snippet_with_count(text: str, max_lines: int = 6, max_chars: int = 400) -> tuple[str, int]:
    """Redact full error text, then keep the most diagnostic complete lines."""
    if not text:
        return "", 0
    text, red_count = redact_secrets(text)
    lines = [ln.rstrip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return "", red_count
    # Prioritize lines containing error keywords, else keep tail.
    keywords = ("error", "exception", "traceback", "failed", "fail", "fatal", "panic", "syntaxerror", "errno")
    hit_indices = [i for i, ln in enumerate(lines) if any(k in ln.lower() for k in keywords)]
    if hit_indices:
        selected_idx = set(hit_indices[-max_lines:])
        chosen = [lines[i] for i in sorted(selected_idx)]
    else:
        chosen = lines[-max_lines:]
    # Trim strictly at line boundaries
    kept: list[str] = []
    total = 0
    for ln in chosen[:max_lines]:
        add = len(ln) + (1 if kept else 0)
        if total + add > max_chars:
            if not kept:
                kept.append("[error line omitted: exceeds snippet limit]")
            break
        kept.append(ln)
        total += add
    return "\n".join(kept), red_count


def classify_tool(name: str) -> str:
    if name in _WRITE_TOOLS:
        return "write"
    if name in _READ_TOOLS:
        return "read"
    if name in _SHELL_TOOLS:
        return "shell"
    low = name.lower()
    if any(k in low for k in ("write", "edit", "patch", "replace")):
        return "write"
    if any(k in low for k in ("read", "view", "grep", "glob")):
        return "read"
    if any(k in low for k in ("shell", "bash", "exec", "command", "terminal")):
        return "shell"
    return "other"


def extract_paths_from_patch(patch_text: str) -> list[str]:
    paths: list[str] = []
    for m in _PATCH_FILE_RE.finditer(patch_text):
        p = m.group(1).strip()
        if p and p not in paths:
            paths.append(p)
    for m in _PATCH_MOVE_RE.finditer(patch_text):
        p = m.group(1).strip()
        if p and p not in paths:
            paths.append(p)
    return paths


def parse_args_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else {}
        except ValueError:
            return {}
    return {}


def unquote_arg(val: str) -> str:
    """Strip outer JSON quotes if a transcript serializes arg values as JSON strings."""
    s = val.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        if s[0] == '"':
            try:
                decoded = json.loads(s)
                if isinstance(decoded, str):
                    return decoded.strip()
            except ValueError:
                pass
        return s[1:-1].strip()
    return s


def extract_tool_target(name: str, args: dict[str, Any]) -> str:
    for key in ("Path", "path", "file_path", "filePath", "TargetFile", "filename", "file"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return unquote_arg(val)
    for key in ("CommandLine", "command", "cmd", "script"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return unquote_arg(val)
    for key in ("patch", "diff", "input"):
        val = args.get(key)
        if isinstance(val, str) and "*** " in val:
            found = extract_paths_from_patch(val)
            if found:
                return found[0]
    return ""


def safe_load_json_line(line: str) -> dict[str, Any] | None:
    line = line.strip()
    if not line:
        return None
    try:
        obj = json.loads(line)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def looks_like_failure(text: str) -> bool:
    if not text:
        return False
    low = text[:800].lower()
    return (
        "exited with code " in low and "exited with code 0" not in low
    ) or "traceback (most recent call last)" in low or "permission denied" in low or "command not found" in low
