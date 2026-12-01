"""Unit and integration tests for ai-usage-stats."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from analytics import analyze_sessions, load_pricing
from generate_report import generate_report
from parsers.claude import parse_claude_sessions
from parsers.gemini import parse_gemini_sessions
from security import redact_text, safe_json_for_script, sanitize_project_name


class SecurityTests(unittest.TestCase):
    def test_redacts_secrets_and_paths(self) -> None:
        raw = "Check sk-ant-api03-secret1234567890 and AIzaSyDummyKeyValue123456789 at /Users/Muxsinjon/secret/file.ts"
        cleaned = redact_text(raw, max_len=160)
        self.assertNotIn("sk-ant-", cleaned)
        self.assertNotIn("AIzaSy", cleaned)
        self.assertNotIn("/Users/Muxsinjon", cleaned)
        self.assertIn("[REDACTED_KEY]", cleaned)

    def test_project_name_normalization(self) -> None:
        self.assertEqual(
            sanitize_project_name("-Users-Muxsinjon-Documents-coding-startups-dastyorcha-kitchen--claude-worktrees-warehouse-tabs"),
            "dastyorcha-kitchen",
        )
        self.assertEqual(
            sanitize_project_name("file:///Users/Muxsinjon/Documents/coding/startups/halqa"),
            "halqa",
        )
        self.assertEqual(
            sanitize_project_name("/Users/Muxsinjon/Library/Application Support/Claude/scratch-workspaces/abc"),
            "Standalone",
        )

    def test_safe_json_escapes_script_tags(self) -> None:
        dumped = safe_json_for_script({"title": "</script><script>alert(1)</script>"})
        self.assertNotIn("</script>", dumped)
        self.assertIn("\\u003c/script\\u003e", dumped)


class ClaudeParserTests(unittest.TestCase):
    def test_dedup_subagents_and_cache_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir = Path(tmp) / "-Users-dev-Documents-coding-personal-my-app"
            proj_dir.mkdir(parents=True)

            session_id = "11111111-2222-3333-4444-555555555555"
            main_file = proj_dir / f"{session_id}.jsonl"
            lines = [
                {
                    "type": "user",
                    "timestamp": "2026-12-01T05:00:00Z",
                    "cwd": "/Users/dev/Documents/coding/personal/my-app--claude-worktrees-feat-x",
                    "message": {"content": "Fix auth token refresh bug with sk-12345678901234567890"},
                },
                # Streaming partial chunk
                {
                    "type": "assistant",
                    "timestamp": "2026-12-01T05:01:00Z",
                    "requestId": "req_1",
                    "message": {
                        "id": "msg_1",
                        "model": "claude-sonnet-5-5",
                        "content": [{"type": "tool_use", "id": "tu_1", "name": "Read", "input": {}}],
                        "usage": {
                            "input_tokens": 100,
                            "output_tokens": 20,
                            "cache_read_input_tokens": 1000,
                            "cache_creation_input_tokens": 500,
                            "cache_creation": {"ephemeral_5m_input_tokens": 500, "ephemeral_1h_input_tokens": 0},
                            "output_tokens_details": {"thinking_tokens": 50},
                        },
                    },
                },
                # Streaming final chunk for same (msg_1, req_1)
                {
                    "type": "assistant",
                    "timestamp": "2026-12-01T05:02:00Z",
                    "requestId": "req_1",
                    "message": {
                        "id": "msg_1",
                        "model": "claude-sonnet-5-5",
                        "content": [
                            {"type": "tool_use", "id": "tu_1", "name": "Read", "input": {}},
                            {"type": "tool_use", "id": "tu_2", "name": "Edit", "input": {}},
                        ],
                        "usage": {
                            "input_tokens": 100,
                            "output_tokens": 200,
                            "cache_read_input_tokens": 1000,
                            "cache_creation_input_tokens": 500,
                            "cache_creation": {"ephemeral_5m_input_tokens": 500, "ephemeral_1h_input_tokens": 0},
                            "output_tokens_details": {"thinking_tokens": 50},
                        },
                    },
                },
            ]
            main_file.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")

            sub_dir = proj_dir / session_id / "subagents"
            sub_dir.mkdir(parents=True)
            (sub_dir / "agent-a1.meta.json").write_text(
                json.dumps({"agentType": "Explore", "description": "Inspect auth middleware"}),
                encoding="utf-8",
            )
            (sub_dir / "agent-a1.jsonl").write_text(
                json.dumps(
                    {
                        "type": "assistant",
                        "timestamp": "2026-12-01T05:01:30Z",
                        "requestId": "req_sub",
                        "message": {
                            "id": "msg_sub",
                            "model": "claude-haiku-5-5",
                            "content": [{"type": "tool_use", "id": "tu_sub", "name": "Grep", "input": {}}],
                            "usage": {
                                "input_tokens": 400,
                                "output_tokens": 80,
                                "cache_read_input_tokens": 600,
                                "cache_creation_input_tokens": 0,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            sessions = parse_claude_sessions(Path(tmp))
            self.assertEqual(len(sessions), 1)
            s = sessions[0]
            self.assertEqual(s["project"], "my-app")
            self.assertNotIn("sk-1234567890", s["title"])
            self.assertEqual(len(s["models"]), 1)
            self.assertEqual(s["models"][0]["output"], 200)
            self.assertEqual(s["models"][0]["cacheWrite"], 500)
            self.assertEqual(s["models"][0]["thinking"], 50)
            self.assertEqual(s["tools"], {"Read": 1, "Edit": 1, "Grep": 1})
            self.assertEqual(len(s["subagents"]), 1)
            self.assertEqual(s["subagents"][0]["role"], "Inspect auth middleware")
            self.assertEqual(s["subagents"][0]["tokens"], 1080)


class GeminiParserTests(unittest.TestCase):
    def test_transcript_db_metadata_and_subagent_rollup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ag_dir = Path(tmp)
            parent_id = "aaaa1111-1111-1111-1111-111111111111"
            child_id = "bbbb2222-2222-2222-2222-222222222222"

            # SQLite metadata DB
            db_path = ag_dir / "conversation_summaries.db"
            conn = sqlite3.connect(db_path)
            conn.execute(
                "CREATE TABLE conversation_summaries (conversation_id text PRIMARY KEY, title text, workspace_uris text, project_id text, parent_conversation_id text, agent_name text)"
            )
            conn.execute("CREATE TABLE conversation_parents (conversation_id TEXT PRIMARY KEY, parent_id TEXT NOT NULL)")
            conn.execute(
                "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?)",
                (parent_id, "Optimize App Tokens", '["file:///Users/dev/Documents/coding/startups/halqa"]', "p1", "", ""),
            )
            conn.execute(
                "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?)",
                (child_id, "Researcher", '["file:///Users/dev/Documents/coding/startups/halqa"]', "p1", parent_id, "Codebase Researcher"),
            )
            conn.execute("INSERT INTO conversation_parents VALUES (?, ?)", (child_id, parent_id))
            conn.commit()
            conn.close()

            p_log = ag_dir / "brain" / parent_id / ".system_generated" / "logs" / "transcript.jsonl"
            p_log.parent.mkdir(parents=True)
            p_log.write_text(
                "\n".join(
                    [
                        json.dumps({"source": "USER_EXPLICIT", "created_at": "2026-12-01T06:00:00Z", "content": "Optimize tokens"}),
                        json.dumps(
                            {
                                "source": "MODEL",
                                "created_at": "2026-12-01T06:01:00Z",
                                "model": "gemini-4-neon-medium",
                                "input_tokens": 5000,
                                "cache_read_tokens": 15000,
                                "output_tokens": 600,
                                "thinking": "x" * 400,
                                "tool_calls": [{"name": "read_file", "args": {"Path": "/Users/dev/Documents/coding/startups/halqa/app.py"}}],
                            }
                        ),
                        json.dumps(
                            {
                                "source": "MODEL",
                                "created_at": "2026-12-01T06:03:00Z",
                                "model": "gemini-4-hydrogen-high",
                                "input_tokens": 2000,
                                "cache_read_tokens": 18000,
                                "output_tokens": 400,
                                "tool_calls": [{"name": "edit_file", "args": {}}],
                            }
                        ),
                    ]
                ),
                encoding="utf-8",
            )

            c_log = ag_dir / "brain" / child_id / ".system_generated" / "logs" / "transcript.jsonl"
            c_log.parent.mkdir(parents=True)
            c_log.write_text(
                json.dumps(
                    {
                        "source": "MODEL",
                        "created_at": "2026-12-01T06:02:00Z",
                        "model": "gemini-4-hydrogen-high",
                        "input_tokens": 1000,
                        "cache_read_tokens": 2000,
                        "output_tokens": 250,
                        "tool_calls": [{"name": "grep_search", "args": {}}],
                    }
                ),
                encoding="utf-8",
            )

            sessions = parse_gemini_sessions(ag_dir)
            self.assertEqual(len(sessions), 1)
            s = sessions[0]
            self.assertEqual(s["project"], "halqa")
            self.assertEqual(s["title"], "Optimize App Tokens")
            self.assertEqual(s["modelSwitches"], 1)
            self.assertEqual(len(s["subagents"]), 1)
            self.assertEqual(s["subagents"][0]["role"], "Codebase Researcher")
            self.assertEqual(s["subagents"][0]["tokens"], 3250)
            self.assertEqual(s["tools"], {"read_file": 1, "edit_file": 1, "grep_search": 1})


class EndToEndReportTests(unittest.TestCase):
    def test_analytics_and_html_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            claude_dir = root / "claude"
            gemini_dir = root / "gemini"
            out_dir = root / "generated-reports"

            proj = claude_dir / "-Users-dev-Documents-coding-personal-demo"
            proj.mkdir(parents=True)
            (proj / "sess1.jsonl").write_text(
                json.dumps(
                    {
                        "type": "assistant",
                        "timestamp": "2026-12-01T08:00:00Z",
                        "cwd": "/Users/dev/Documents/coding/personal/demo",
                        "requestId": "r1",
                        "message": {
                            "id": "m1",
                            "model": "claude-opus-5-5",
                            "content": [{"type": "tool_use", "id": "t1", "name": "Edit", "input": {}}],
                            "usage": {
                                "input_tokens": 10000,
                                "output_tokens": 2000,
                                "cache_read_input_tokens": 50000,
                                "cache_creation_input_tokens": 0,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            out_path, data = generate_report(
                out_dir=out_dir,
                claude_dir=claude_dir,
                gemini_dir=gemini_dir,
                now=datetime(2026, 12, 1, 12, 0, 0),
            )
            self.assertTrue(out_path.exists())
            self.assertEqual(out_path.parent.name, "generated-reports")
            self.assertEqual(out_path.name, "report-2026-12-01-120000.html")
            self.assertEqual(len(data["sessions"]), 1)
            self.assertEqual(data["owner"]["devPage"], "https://www.muxsinjon.uz/dev")

            html = out_path.read_text(encoding="utf-8")
            self.assertIn("https://www.muxsinjon.uz/dev", html)
            self.assertIn("Muxsinjon Maxsudovich", html)
            self.assertNotIn("/Users/dev/Documents", html)
            self.assertIn("Claude 5.5 Opus", html)

            # Verify analytics pricing directly
            pricing = load_pricing()
            enriched = analyze_sessions(parse_claude_sessions(claude_dir), pricing)
            self.assertGreater(enriched[0]["models"][0]["cost"], 0.0)
            self.assertGreater(enriched[0]["cacheSaved"], 0.0)


if __name__ == "__main__":
    unittest.main()
