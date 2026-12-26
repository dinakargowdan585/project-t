"""Secret redaction helpers (pure Python stdlib)."""

from __future__ import annotations

import re

_PEM_CLOSED = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"[\s\S]*?"
    r"-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_PEM_OPEN = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"(?:\r?\n[A-Za-z0-9+/=]{16,}(?=\r?\n|$)){1,}"
)
_DB_URL = re.compile(
    r"(?i)((?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|"
    r"amqp|amqps|mssql|sqlserver|oracle|sqlite|ftp|sftp|https?)://"
    r"[^/\s:@'\"]+:)"
    r"([^@\s/'\"]+)"
    r"(@)"
)
_ASSIGNMENT = re.compile(
    r"(?i)(\b[A-Za-z0-9_]*(?:"
    r"secret_access_key|access_key_id|access_key|secret_key|private_key|"
    r"api_key|apikey|auth_token|access_token|refresh_token|session_token|"
    r"client_secret|bearer_token|token|secret|password|passwd"
    r")\s*(?:=(?!=)|:)\s*['\"]?)"
    r"(?!\[REDACTED\]|None\b|null\b|undefined\b|True\b|False\b|os\.environ|process\.env)"
    r"([A-Za-z0-9._\-/+]{8,}={0,2})"
)

_WHOLE_PATTERNS = (
    _PEM_CLOSED,
    _PEM_OPEN,
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{25,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"),
)

_PREFIX_PATTERNS = (
    re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[A-Za-z0-9._\-+/=]{12,}"),
    _ASSIGNMENT,
)


def redact_secrets(text: str) -> tuple[str, int]:
    """Mask secrets in text and return (redacted_text, replacement_count)."""
    if not text:
        return text, 0
    count = 0
    out = text

    for pat in _WHOLE_PATTERNS:
        def _repl(_m: re.Match[str]) -> str:
            nonlocal count
            count += 1
            return "[REDACTED]"
        out = pat.sub(_repl, out)

    def _repl_url(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return f"{m.group(1)}[REDACTED]{m.group(3)}"
    out = _DB_URL.sub(_repl_url, out)

    for pat in _PREFIX_PATTERNS:
        def _repl_pref(m: re.Match[str]) -> str:
            nonlocal count
            count += 1
            return f"{m.group(1)}[REDACTED]"
        out = pat.sub(_repl_pref, out)

    return out, count
