"""Registry of supported CLI agent session parsers."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

from ..models import ParsedSession, SessionRef
from . import agy, claude, codex, gemini, opencode

PARSERS: dict[str, ModuleType] = {
    "agy": agy,
    "claude": claude,
    "codex": codex,
    "opencode": opencode,
    "gemini": gemini,
}

AGENT_ORDER = ("agy", "claude", "codex", "opencode", "gemini")


def _cwd_matches(session_cwd: str, target_cwd: Path) -> bool:
    if not session_cwd:
        return False
    try:
        s = Path(session_cwd).resolve()
        t = target_cwd.resolve()
        return s == t or t in s.parents or s in t.parents
    except OSError:
        return False


def discover_sessions(
    agents: list[str] | None = None,
    limit: int = 50,
    cwd_filter: Path | None = None,
    query: str = "",
) -> list[SessionRef]:
    selected = agents if agents else list(AGENT_ORDER)
    results: list[SessionRef] = []
    q = query.strip().lower()

    for name in selected:
        mod = PARSERS.get(name)
        if not mod:
            continue
        for ref in mod.discover(limit=limit):
            if cwd_filter and not _cwd_matches(ref.cwd, cwd_filter):
                continue
            if q:
                haystack = f"{ref.agent} {ref.title} {ref.cwd} {ref.session_id} {ref.project_name}".lower()
                if q not in haystack:
                    continue
            results.append(ref)

    results.sort(key=lambda r: r.updated_at, reverse=True)
    return results[:limit]


def parse_session(ref: SessionRef) -> ParsedSession:
    mod = PARSERS.get(ref.agent)
    if not mod:
        raise ValueError(f"Unknown agent: {ref.agent}")
    return mod.parse(ref)
