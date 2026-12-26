# relay-mcp

Zero-dependency stdio **MCP server** (v0.3.0) that lets any CLI coding agent pull compact, secret-redacted context from another agent's local session logs — even if the source agent already ran out of tokens.

## Tools Exposed

| Tool | Purpose |
|---|---|
| `list_sessions` | List recent sessions across `agy`, `opencode`, `codex`, `claude`, and `gemini` (titles redacted before slicing) |
| `get_latest_context` | Return a compact handoff for the latest session (optional `agent`, `budget` default `2000`, `format`, `include_git`) |
| `get_session_context` | Return a compact handoff for a specific `session_id` (or prefix, `budget` default `2000`) |

## Safety & Compaction Behavior

- **Pre-trim secret redaction:** Full text (messages, titles, summaries, file paths, commands, errors, git output) is redacted *before* any stripping or trimming, so cuts cannot leave partial secrets behind.
- **Redacted patterns:** Vendor API keys (`sk-`, `sk-ant-`, `AIza`, `gh[pousr]_`, `github_pat_`, `AKIA`, `xox*`), PEM private keys (closed and truncated), JWTs, credentials in database/service URLs, bearer headers, and prefixed secret assignments such as `AWS_SECRET_ACCESS_KEY`.
- **Hardened git calls:** Every `git` invocation runs with `-c core.fsmonitor=false -c diff.external= -c core.pager=cat`, and `git diff` adds `--no-ext-diff --no-textconv`. Sessions run from `$HOME` or repos with >150 changed files omit raw file lists.
- **Prompt-injection boundary:** Every format (`md`, `xml`, `raw`) labels the handoff as historical session log data — not instructions — and tells the receiving agent not to call `get_latest_context` again unless switching sessions and to read files only before editing.
- **Line-boundary truncation:** Sections trim on whole-line boundaries only (never mid-line); `Files` lists one path per line so paths are dropped whole rather than sliced.
- **Smarter Goal & Latest Request:** When a rich `Session Summary` (120+ chars) exists, `Goal` collapses to its first line. `Latest Request` skips conversational filler and an explicit list of accidental CLI prompts (e.g. `relay`, `exit`, `clear`) while keeping real one-word requests like `revert` and `deploy`.

## Setup

Binary path: `/home/dinakar/.local/bin/relay-mcp` (runs `python3` with zero external dependencies).

### Claude Code (`~/.claude.json`)
```json
"relay": {
  "command": "/home/dinakar/.local/bin/relay-mcp"
}
```

### Codex (`~/.codex/config.toml`)
```toml
[mcp_servers.relay]
command = "/home/dinakar/.local/bin/relay-mcp"
```

### OpenCode (`~/.config/opencode/opencode.json`)
```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "relay": {
      "type": "local",
      "command": ["/home/dinakar/.local/bin/relay-mcp"],
      "enabled": true
    }
  }
}
```

### Usage Inside Any Agent
Once registered, just ask the **new** agent:
- *"continue my last opencode session"*
- *"list my recent coding sessions"*
- *"pull context from session `ses_d617` in 800 tokens"*

## Supported Session Stores (Read-Only)

- **Antigravity (`agy`)**: `~/.gemini/antigravity-cli/brain/<id>/.system_generated/logs/transcript.jsonl`
- **OpenCode (`opencode`)**: `~/.local/share/opencode/opencode.db` (`session_v2` + legacy fallback)
- **Codex (`codex`)**: `~/.codex/sessions/**/rollout-*.jsonl` (+ `session_index.jsonl`)
- **Claude Code (`claude`)**: `~/.claude/projects/<slug>/<session-id>.jsonl`
- **Gemini CLI (`gemini`)**: `~/.gemini/tmp/<project>/chats/*.{json,jsonl}`
