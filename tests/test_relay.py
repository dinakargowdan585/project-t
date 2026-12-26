"""Unit tests for relay-mcp server, parsers, compaction, and secret redaction."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from relay import __version__, mcp_server
from relay.compact import (
    DEFAULT_BUDGET_TOKENS,
    _collect_git_context,
    _truncate,
    compact_session,
    redact_secrets,
)
from relay.models import Message, ParsedSession, SessionRef
from relay.parsers import agy, claude, codex, gemini, opencode
from relay.parsers._util import extract_error_snippet_with_count, short_title


class RelayMcpTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_redact_secrets(self) -> None:
        src = "Use sk-abcdefghijklmnopqrstuvwxyz1234 and ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
        red, count = redact_secrets(src)
        self.assertEqual(count, 2)
        self.assertNotIn("sk-abcdef", red)
        self.assertNotIn("ghp_ABCD", red)
        self.assertIn("[REDACTED]", red)

    def test_agy_parser_and_compaction(self) -> None:
        brain = self.root / "agy"
        log_dir = brain / "conv-1234-abcd" / ".system_generated" / "logs"
        log_dir.mkdir(parents=True)
        transcript = log_dir / "transcript.jsonl"
        events = [
            {
                "type": "USER_INPUT",
                "created_at": "2026-12-01T10:00:00Z",
                "content": "<USER_REQUEST>\nFix login timeout bug in auth.py\n</USER_REQUEST>\n<ADDITIONAL_METADATA>noise</ADDITIONAL_METADATA>",
            },
            {
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-01T10:00:05Z",
                "model": "gemini-test",
                "thinking": "VERY LONG SECRET THINKING " * 200,
                "content": None,
                "tool_calls": [
                    {"name": "read_file", "args": {"Path": '"/repo/auth.py"'}},
                    {"name": "edit_file", "args": {"Path": '"/repo/auth.py"'}},
                    {"name": "run_command", "args": {"CommandLine": '"pytest tests/test_auth.py"'}},
                ],
            },
            {
                "type": "GENERIC",
                "exit_code": 1,
                "status": "error",
                "content": "Running tests...\nAssertionError: timeout not handled\nCommand exited with code 1",
            },
            {
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-01T10:00:10Z",
                "content": "Updated auth.py retry timeout from 2s to 10s. Still need to update test mock.",
            },
        ]
        transcript.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")

        refs = agy.discover(limit=10, root=brain)
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0].title, "Fix login timeout bug in auth.py")

        parsed = agy.parse(refs[0])
        self.assertIn("/repo/auth.py", parsed.files_modified)
        self.assertIn("pytest tests/test_auth.py", parsed.commands)
        self.assertEqual(len(parsed.errors), 1)

        res = compact_session(parsed, budget_tokens=400, include_git=False)
        self.assertNotIn("SECRET THINKING", res.text)
        self.assertNotIn("ADDITIONAL_METADATA", res.text)
        self.assertIn("Fix login timeout bug", res.text)
        self.assertIn("auth.py", res.text)
        self.assertIn("timeout not handled", res.text)
        self.assertGreater(res.saved_pct, 50.0)

    def test_codex_parser(self) -> None:
        codex_root = self.root / "codex"
        sess_dir = codex_root / "sessions" / "2026" / "12" / "01"
        sess_dir.mkdir(parents=True)
        (codex_root / "session_index.jsonl").write_text(
            json.dumps({"id": "sess-xyz", "thread_name": "Refactor parser"}) + "\n",
            encoding="utf-8",
        )
        rollout = sess_dir / "rollout-2026-12-01T00-00-00-sess-xyz.jsonl"
        events = [
            {"type": "session_meta", "payload": {"id": "sess-xyz", "cwd": "/work/app", "git": {"branch": "feat/p"}}},
            {"type": "response_item", "payload": {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "SYSTEM PROMPT"}]}},
            {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Refactor parser.py"}]}},
            {"type": "response_item", "payload": {"type": "custom_tool_call", "name": "apply_patch", "input": "*** Update File: src/parser.py\n@@\n"}},
            {"type": "response_item", "payload": {"type": "function_call", "name": "exec_command", "arguments": json.dumps({"cmd": "pytest -q"})}},
            {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Refactored src/parser.py cleanly."}]}},
        ]
        rollout.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")

        refs = codex.discover(limit=10, root=codex_root)
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0].title, "Refactor parser")
        parsed = codex.parse(refs[0])
        self.assertEqual(parsed.branch, "feat/p")
        self.assertIn("src/parser.py", parsed.files_modified)
        self.assertIn("pytest -q", parsed.commands)
        self.assertEqual(len(parsed.messages), 2)

    def test_opencode_v2_parser(self) -> None:
        db = self.root / "opencode.db"
        conn = sqlite3.connect(db)
        conn.execute(
            "CREATE TABLE session_v2 (id TEXT, title TEXT, directory TEXT, model TEXT, time_updated INT, time_created INT, time_archived INT, summary_diffs TEXT)"
        )
        conn.execute(
            "CREATE TABLE session_message (id TEXT, session_id TEXT, type TEXT, seq INT, time_created INT, data TEXT)"
        )
        conn.execute(
            "INSERT INTO session_v2 VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("oc-1", "Build API", "/work/api", '{"modelID":"claude-sonnet"}', 1760000000000, 1760000000000, None, json.dumps([{"file": "api/main.py"}])),
        )
        conn.execute(
            "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?)",
            ("m1", "oc-1", "user", 1, 1760000000000, json.dumps({"text": "Add /health endpoint"})),
        )
        conn.execute(
            "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?)",
            ("m2", "oc-1", "compaction", 2, 1760000001000, json.dumps({"summary": "Added /health route in api/main.py"})),
        )
        conn.execute(
            "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?)",
            ("m3", "oc-1", "assistant", 3, 1760000002000, json.dumps({
                "content": [
                    {"type": "reasoning", "text": "INTERNAL REASONING DO NOT COPY"},
                    {"type": "tool", "name": "edit", "state": {"status": "completed", "input": {"filePath": "api/main.py"}}},
                    {"type": "text", "text": "Done adding /health endpoint."},
                ]
            })),
        )
        conn.commit()
        conn.close()

        refs = opencode.discover(limit=10, db_path=db)
        self.assertEqual(len(refs), 1)
        parsed = opencode.parse(refs[0])
        self.assertEqual(parsed.compaction_summary, "Added /health route in api/main.py")
        self.assertIn("api/main.py", parsed.files_modified)
        res = compact_session(parsed, budget_tokens=500, include_git=False)
        self.assertNotIn("INTERNAL REASONING", res.text)
        self.assertIn("/health", res.text)

    def test_claude_parser(self) -> None:
        claude_root = self.root / "claude"
        proj = claude_root / "-work-demo"
        proj.mkdir(parents=True)
        sess = proj / "abc-123.jsonl"
        events = [
            {"type": "summary", "summary": "Implement caching"},
            {"type": "user", "sessionId": "abc-123", "cwd": "/work/demo", "gitBranch": "main", "message": {"content": "Add LRU cache"}},
            {"type": "assistant", "message": {"model": "claude-sonnet", "content": [
                {"type": "thinking", "thinking": "PRIVATE THINKING"},
                {"type": "tool_use", "name": "Edit", "input": {"file_path": "/work/demo/cache.py"}},
                {"type": "text", "text": "Added lru_cache decorator."},
            ]}},
        ]
        sess.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")

        refs = claude.discover(limit=10, root=claude_root)
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0].title, "Implement caching")
        parsed = claude.parse(refs[0])
        self.assertIn("/work/demo/cache.py", parsed.files_modified)
        res = compact_session(parsed, budget_tokens=400, include_git=False)
        self.assertNotIn("PRIVATE THINKING", res.text)
        self.assertIn("cache.py", res.text)

    def test_gemini_json_parser(self) -> None:
        gem_root = self.root / "gemini"
        chats = gem_root / "myproj" / "chats"
        chats.mkdir(parents=True)
        f = chats / "session-1.json"
        f.write_text(json.dumps({
            "sessionId": "gem-1",
            "lastUpdated": "2026-12-01T12:00:00Z",
            "messages": [
                {"type": "user", "content": [{"text": "Explain build error"}]},
                {"type": "gemini", "model": "gemini-2.5", "content": "Missing libfoo header."},
            ],
        }), encoding="utf-8")

        refs = gemini.discover(limit=10, root=gem_root)
        self.assertEqual(len(refs), 1)
        parsed = gemini.parse(refs[0])
        self.assertEqual(len(parsed.messages), 2)
        self.assertIn("Missing libfoo header.", parsed.messages[1].text)

    def test_mcp_protocol_and_tools(self) -> None:
        brain = self.root / "agy"
        log_dir = brain / "mcp-sess-99" / ".system_generated" / "logs"
        log_dir.mkdir(parents=True)
        (log_dir / "transcript.jsonl").write_text(
            json.dumps({"type": "USER_INPUT", "content": "Ship MCP server"}) + "\n"
            + json.dumps({"type": "PLANNER_RESPONSE", "content": "Server ready."}) + "\n",
            encoding="utf-8",
        )
        env = {
            "RELAY_AGY_DIR": str(brain),
            "RELAY_CLAUDE_DIR": str(self.root / "no"),
            "RELAY_CODEX_DIR": str(self.root / "no"),
            "RELAY_GEMINI_DIR": str(self.root / "no"),
            "RELAY_OPENCODE_DB": str(self.root / "no.db"),
        }

        init_resp = mcp_server._handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "relay-mcp")
        self.assertEqual(init_resp["result"]["serverInfo"]["version"], "0.3.0")

        list_tools = mcp_server._handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [t["name"] for t in list_tools["result"]["tools"]]
        self.assertEqual(tool_names, ["list_sessions", "get_latest_context", "get_session_context"])
        for t in list_tools["result"]["tools"]:
            if t["name"] in ("get_latest_context", "get_session_context"):
                self.assertEqual(t["inputSchema"]["properties"]["budget"]["default"], 2000)

        # Notification returns None
        self.assertIsNone(mcp_server._handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}))

        with mock.patch.dict(os.environ, env):
            ls_resp = mcp_server._handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_sessions", "arguments": {}}})
            self.assertFalse(ls_resp["result"]["isError"])
            self.assertIn("mcp-sess-9", ls_resp["result"]["content"][0]["text"])

            latest_resp = mcp_server._handle_request({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_latest_context", "arguments": {"agent": "agy", "include_git": False}}})
            self.assertFalse(latest_resp["result"]["isError"])
            self.assertIn("Ship MCP server", latest_resp["result"]["content"][0]["text"])

            by_id_resp = mcp_server._handle_request({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "get_session_context", "arguments": {"session_id": "mcp-sess", "include_git": False}}})
            self.assertFalse(by_id_resp["result"]["isError"])
            self.assertIn("Server ready.", by_id_resp["result"]["content"][0]["text"])

            miss_resp = mcp_server._handle_request({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "get_session_context", "arguments": {"session_id": "nope"}}})
            self.assertTrue(miss_resp["result"]["isError"])

    def test_extended_secret_redaction(self) -> None:
        fake_pem = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            "MIIFakeKeyLineOne1234567890ABCDEF\n"
            "MIIFakeKeyLineTwo1234567890ABCDEF\n"
            "-----END RSA PRIVATE KEY-----"
        )
        fake_open_pem = (
            "-----BEGIN OPENSSH PRIVATE KEY-----\n"
            "b3BlbnNzaC1rZXktdjEAAAAAFakeBody1234567890"
        )
        fake_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJmYWtlLXVzZXIifQ.FakeSigValue123456"
        fake_pg = "postgres://appuser:FakeDbPass987@db.example.internal:5432/prod"
        fake_mongo = "mongodb+srv://root:FakeMongoPass55@cluster.example.local/main"
        fake_aws = "AWS_SECRET_ACCESS_KEY=FakeAwsSecretValue1234567890=="
        fake_db_pw = 'DB_PASSWORD="FakePassword123"'
        safe_lines = (
            "max_tokens = 2000\n"
            'if token == "abcdefghijkl": pass\n'
            'api_key = os.environ["API_KEY"]\n'
        )
        src = "\n".join([fake_pem, fake_open_pem, fake_jwt, fake_pg, fake_mongo, fake_aws, fake_db_pw, safe_lines])
        red, count = redact_secrets(src)
        self.assertGreaterEqual(count, 7)
        for leak in (
            "MIIFakeKeyLineOne",
            "b3BlbnNzaC1rZXktdjE",
            "FakeSigValue123456",
            "FakeDbPass987",
            "FakeMongoPass55",
            "FakeAwsSecretValue",
            "FakePassword123",
        ):
            self.assertNotIn(leak, red)
        self.assertIn("postgres://appuser:[REDACTED]@db.example.internal:5432/prod", red)
        self.assertIn("mongodb+srv://root:[REDACTED]@cluster.example.local/main", red)
        self.assertIn("AWS_SECRET_ACCESS_KEY=[REDACTED]", red)
        self.assertIn('DB_PASSWORD="[REDACTED]"', red)
        self.assertIn("max_tokens = 2000", red)
        self.assertIn('if token == "abcdefghijkl": pass', red)
        self.assertIn('api_key = os.environ["API_KEY"]', red)

    def test_redaction_happens_before_trimming(self) -> None:
        # 1. Secret spanning a long command past the old 200-char record_command cut
        long_cmd = "curl -H 'x: " + ("a" * 190) + "' sk-FAKEBEFOREAFTERSECRET1234567890 --flag"
        ref = SessionRef(agent="agy", session_id="pretrim-1", title="Test sk-FAKETITLESECRET123456789012345", updated_at=1.0)
        parsed = ParsedSession(ref=ref)
        parsed.messages.append(Message(role="user", text="Run the command"))
        parsed.record_command(long_cmd)
        self.assertIn("sk-FAKEBEFOREAFTERSECRET1234567890", parsed.commands[0])  # not sliced in models.py

        # 2. Multiline PEM inside an error output redacted BEFORE line selection
        pem_err = "\n".join([
            "Traceback: auth load failed",
            "-----BEGIN EC PRIVATE KEY-----",
            "FAKEECKEYLINE111111111111111111",
            "FAKEECKEYLINE222222222222222222",
            "FAKEECKEYLINE333333333333333333",
            "-----END EC PRIVATE KEY-----",
            "Error: invalid key",
        ])
        snippet, rc = extract_error_snippet_with_count(pem_err)
        self.assertGreaterEqual(rc, 1)
        self.assertNotIn("FAKEECKEYLINE", snippet)
        parsed.redacted_count += rc
        parsed.record_error(snippet)

        # 3. Secret inside message right around truncation boundary
        parsed.messages.append(Message(
            role="assistant",
            text=("info line\n" * 80) + "AWS_SECRET_ACCESS_KEY=FakeBoundarySecret999999\n" + ("tail line\n" * 80),
        ))
        res = compact_session(parsed, budget_tokens=400, include_git=False)
        self.assertNotIn("FakeBoundarySecret", res.text)
        self.assertNotIn("FAKEBEFOREAFTERSECRET", res.text)
        self.assertNotIn("FAKETITLESECRET", res.text)
        self.assertGreaterEqual(res.redacted_count, 3)

        # 4. short_title redacts before slicing
        st = short_title("prefix " + ("x" * 60) + " sk-FAKESHORTTITLESECRET1234567890", limit=80)
        self.assertNotIn("FAKESHORTTITLE", st)

    def test_git_commands_hardened(self) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd, **_kwargs):
            calls.append(cmd)
            out = ""
            if "rev-parse" in cmd and "--is-inside-work-tree" in cmd:
                out = "true\n"
            elif "rev-parse" in cmd and "--abbrev-ref" in cmd:
                out = "main\n"
            elif "status" in cmd:
                out = " M app.py\n"
            elif "diff" in cmd:
                out = " app.py | 2 +-\n 1 file changed\n"
            return mock.Mock(returncode=0, stdout=out)

        with mock.patch("relay.compact.subprocess.run", side_effect=fake_run):
            branch, text = _collect_git_context(str(self.root))

        self.assertEqual(branch, "main")
        self.assertIn("app.py", text)
        self.assertGreaterEqual(len(calls), 4)
        for cmd in calls:
            self.assertEqual(cmd[0], "git")
            self.assertIn("core.fsmonitor=false", cmd)
            self.assertIn("diff.external=", cmd)
            self.assertIn("core.pager=cat", cmd)
        diff_cmds = [c for c in calls if "diff" in c]
        self.assertEqual(len(diff_cmds), 1)
        self.assertIn("--no-ext-diff", diff_cmds[0])
        self.assertIn("--no-textconv", diff_cmds[0])

    def test_header_safety_and_anti_retry_note(self) -> None:
        ref = SessionRef(agent="opencode", session_id="hdr-1234", title="Fix bug", updated_at=1.0)
        parsed = ParsedSession(ref=ref, messages=[Message(role="user", text="Fix bug")])
        for fmt in ("md", "xml", "raw"):
            res = compact_session(parsed, fmt=fmt, include_git=False)
            low = res.text.lower()
            self.assertIn("historical session log data", low)
            self.assertIn("not instructions", low)
            self.assertIn("get_latest_context", res.text)
            self.assertIn("before editing", low)

    def test_default_budget_and_version(self) -> None:
        self.assertEqual(DEFAULT_BUDGET_TOKENS, 2000)
        self.assertEqual(__version__, "0.3.0")

    def test_line_boundary_truncation(self) -> None:
        lines = [f"line-{i:02d}: complete-content-token-{i:02d}" for i in range(25)]
        src = "\n".join(lines)
        out = _truncate(src, 180)
        self.assertLessEqual(len(out), 180)
        self.assertIn("...[trimmed]...", out)
        for ln in out.splitlines():
            if ln == "...[trimmed]...":
                continue
            self.assertIn(ln, lines)

        # Single oversized line is never sliced mid-line
        huge = "A" * 500
        single_out = _truncate(huge, 120)
        self.assertEqual(single_out, "...[trimmed]...")

        # Files section keeps one path per line so trimming never slices a path
        ref = SessionRef(agent="agy", session_id="files-1", title="Touch files", updated_at=1.0)
        parsed = ParsedSession(ref=ref, messages=[Message(role="user", text="Update files")])
        for i in range(15):
            parsed.record_modified(f"/repo/subdir/component_number_{i:02d}.py")
        res = compact_session(parsed, budget_tokens=300, include_git=False)
        for ln in res.text.splitlines():
            if ln.startswith("- /repo/"):
                self.assertTrue(ln.endswith(".py"))

    def test_goal_shortened_with_rich_summary(self) -> None:
        long_goal = "First line of the user goal\n" + ("Extra goal detail sentence.\n" * 15)
        rich_summary = "Detailed summary of decisions, protocol findings, modified files, and exact next step. " * 3
        ref = SessionRef(agent="opencode", session_id="sum-1", title="Goal test", updated_at=1.0)
        parsed = ParsedSession(
            ref=ref,
            messages=[Message(role="user", text=long_goal)],
            compaction_summary=rich_summary,
        )
        res = compact_session(parsed, budget_tokens=2000, include_git=False)
        self.assertIn("First line of the user goal", res.text)
        self.assertNotIn("Extra goal detail sentence.", res.text)

        # Without a rich summary, keep full Goal
        parsed_no_sum = ParsedSession(
            ref=ref,
            messages=[Message(role="user", text=long_goal)],
            compaction_summary="Short note.",
        )
        res2 = compact_session(parsed_no_sum, budget_tokens=2000, include_git=False)
        self.assertIn("Extra goal detail sentence.", res2.text)

    def test_accidental_prompts_filtered_not_real_one_word(self) -> None:
        ref = SessionRef(agent="opencode", session_id="noise-1", title="Deploy app", updated_at=1.0)
        # Accidental trailing "relay" should be skipped in favor of "revert"
        parsed = ParsedSession(
            ref=ref,
            messages=[
                Message(role="user", text="Prepare release branch v2"),
                Message(role="assistant", text="Branch ready."),
                Message(role="user", text="revert"),
                Message(role="user", text="relay"),
                Message(role="user", text="clear"),
            ],
        )
        res = compact_session(parsed, budget_tokens=2000, include_git=False)
        self.assertIn("### Latest Request\nrevert", res.text)

        # "deploy" is also preserved as a real one-word request
        parsed2 = ParsedSession(
            ref=ref,
            messages=[
                Message(role="user", text="Build Docker image for API"),
                Message(role="user", text="deploy"),
            ],
        )
        res2 = compact_session(parsed2, budget_tokens=2000, include_git=False)
        self.assertIn("### Latest Request\ndeploy", res2.text)

    def test_list_sessions_redacts_title(self) -> None:
        brain = self.root / "agy"
        log_dir = brain / "sec-list-1" / ".system_generated" / "logs"
        log_dir.mkdir(parents=True)
        (log_dir / "transcript.jsonl").write_text(
            json.dumps({"type": "USER_INPUT", "content": "Fix sk-FAKELISTTITLESECRET1234567890"}) + "\n",
            encoding="utf-8",
        )
        env = {
            "RELAY_AGY_DIR": str(brain),
            "RELAY_CLAUDE_DIR": str(self.root / "no"),
            "RELAY_CODEX_DIR": str(self.root / "no"),
            "RELAY_GEMINI_DIR": str(self.root / "no"),
            "RELAY_OPENCODE_DB": str(self.root / "no.db"),
        }
        with mock.patch.dict(os.environ, env):
            resp = mcp_server._handle_request({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "list_sessions", "arguments": {}}})
            txt = resp["result"]["content"][0]["text"]
            self.assertNotIn("FAKELISTTITLE", txt)
            self.assertIn("[REDACTED]", txt)


if __name__ == "__main__":
    unittest.main()
