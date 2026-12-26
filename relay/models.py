"""Normalized data structures shared across agent session parsers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SessionRef:
    """Lightweight metadata used for listing and picking sessions."""

    agent: str
    session_id: str
    title: str
    updated_at: float  # epoch seconds
    cwd: str = ""
    path: Path | None = None
    model: str = ""
    message_count: int = 0
    raw_bytes: int = 0
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def project_name(self) -> str:
        if self.cwd:
            return Path(self.cwd).name or self.cwd
        return self.extra.get("project", "")


@dataclass
class Message:
    role: str  # "user" | "assistant"
    text: str
    timestamp: float | None = None


@dataclass
class ToolEvent:
    name: str
    kind: str  # "read" | "write" | "shell" | "other"
    target: str = ""  # file path or command string
    ok: bool = True
    error: str = ""


@dataclass
class ParsedSession:
    ref: SessionRef
    messages: list[Message] = field(default_factory=list)
    tool_events: list[ToolEvent] = field(default_factory=list)
    files_modified: list[str] = field(default_factory=list)
    files_read: list[str] = field(default_factory=list)
    commands: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    compaction_summary: str = ""
    branch: str = ""
    raw_chars: int = 0
    redacted_count: int = 0

    def record_modified(self, path: str) -> None:
        p = path.strip()
        if p and p not in self.files_modified:
            self.files_modified.append(p)

    def record_read(self, path: str) -> None:
        p = path.strip()
        if p and p not in self.files_read:
            self.files_read.append(p)

    def record_command(self, cmd: str) -> None:
        c = " ".join(cmd.strip().split())
        if not c:
            return
        if c not in self.commands:
            self.commands.append(c)

    def record_error(self, err: str) -> None:
        e = err.strip()
        if e and e not in self.errors:
            self.errors.append(e)
