"""Parser for local Claude Code session logs (~/.claude/projects)."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from security import redact_text, sanitize_project_name

_TAG_STRIP_RE = re.compile(r"<[a-zA-Z0-9_-]+>.*?</[a-zA-Z0-9_-]+>", re.DOTALL)


def parse_iso_local(ts: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string and convert it to local timezone."""
    if not ts or not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.astimezone()
        return dt.astimezone()
    except ValueError:
        return None


def _extract_user_text(entry: dict[str, Any]) -> str:
    if entry.get("isMeta"):
        return ""
    msg = entry.get("message")
    content: Any = msg.get("content") if isinstance(msg, dict) else entry.get("content")
    text = ""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        text = " ".join(parts)
    text = _TAG_STRIP_RE.sub(" ", text).strip()
    if not text or text.startswith("[Request interrupted"):
        return ""
    return redact_text(text, max_len=72)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        records.append(obj)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return records


def _extract_turns_and_tools(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deduplicate streaming assistant chunks and extract finalized turns + tool counts."""
    deduped: dict[str, dict[str, Any]] = {}
    seen_tool_ids: set[str] = set()
    tools: dict[str, int] = defaultdict(int)
    order: list[str] = []

    for idx, rec in enumerate(records):
        if rec.get("type") != "assistant":
            continue
        msg = rec.get("message")
        if not isinstance(msg, dict):
            continue
        model = str(msg.get("model") or "")
        if not model or model == "<synthetic>":
            continue

        # Count tool_use blocks once per tool call ID
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                tool_name = str(block.get("name") or "").strip()
                if not tool_name:
                    continue
                tool_id = str(block.get("id") or "")
                if tool_id:
                    if tool_id in seen_tool_ids:
                        continue
                    seen_tool_ids.add(tool_id)
                tools[tool_name] += 1

        usage = msg.get("usage")
        if not isinstance(usage, dict):
            continue

        msg_id = str(msg.get("id") or "")
        req_id = str(rec.get("requestId") or "")
        if msg_id or req_id:
            key = f"{msg_id}:{req_id}"
        else:
            key = f"row:{rec.get('uuid') or idx}"

        input_tok = int(usage.get("input_tokens") or 0)
        output_tok = int(usage.get("output_tokens") or 0)
        cache_read = int(usage.get("cache_read_input_tokens") or 0)
        cache_write = int(usage.get("cache_creation_input_tokens") or 0)
        cc_detail = usage.get("cache_creation") if isinstance(usage.get("cache_creation"), dict) else {}
        cache_write_5m = int(cc_detail.get("ephemeral_5m_input_tokens") or 0)
        cache_write_1h = int(cc_detail.get("ephemeral_1h_input_tokens") or 0)
        if cache_write and (cache_write_5m + cache_write_1h) == 0:
            cache_write_5m = cache_write

        out_detail = usage.get("output_tokens_details") if isinstance(usage.get("output_tokens_details"), dict) else {}
        thinking_tok = int(out_detail.get("thinking_tokens") or 0)

        turn_data = {
            "model": model,
            "timestamp": rec.get("timestamp"),
            "input": input_tok,
            "output": output_tok,
            "cached": cache_read,
            "cacheWrite": cache_write,
            "cacheWrite5m": cache_write_5m,
            "cacheWrite1h": cache_write_1h,
            "thinking": thinking_tok,
            "isSidechain": bool(rec.get("isSidechain")),
        }

        if key not in deduped:
            deduped[key] = turn_data
            order.append(key)
        else:
            prev = deduped[key]
            # Prefer the finalized chunk with higher output/total tokens
            if (output_tok, input_tok + cache_read + cache_write) >= (
                prev["output"],
                prev["input"] + prev["cached"] + prev["cacheWrite"],
            ):
                deduped[key] = turn_data

    return [deduped[k] for k in order], dict(tools)


def _parse_subagent_file(jsonl_path: Path) -> dict[str, Any] | None:
    records = _load_jsonl(jsonl_path)
    if not records:
        return None
    turns, tools = _extract_turns_and_tools(records)
    if not turns:
        return None

    role = ""
    meta_path = jsonl_path.with_suffix(".meta.json")
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8", errors="replace"))
            desc = str(meta.get("description") or "").strip()
            agent_type = str(meta.get("agentType") or "").strip()
            role = redact_text(desc or agent_type, max_len=48)
        except (OSError, json.JSONDecodeError):
            role = ""
    if not role:
        role = "Subagent"

    by_model: dict[str, dict[str, int]] = defaultdict(
        lambda: {"input": 0, "output": 0, "cached": 0, "cacheWrite": 0, "cacheWrite5m": 0, "cacheWrite1h": 0, "thinking": 0, "turns": 0}
    )
    for t in turns:
        bucket = by_model[t["model"]]
        bucket["input"] += t["input"]
        bucket["output"] += t["output"]
        bucket["cached"] += t["cached"]
        bucket["cacheWrite"] += t["cacheWrite"]
        bucket["cacheWrite5m"] += t["cacheWrite5m"]
        bucket["cacheWrite1h"] += t["cacheWrite1h"]
        bucket["thinking"] += t["thinking"]
        bucket["turns"] += 1

    total_tokens = sum(
        t["input"] + t["output"] + t["cached"] + t["cacheWrite"] + t["thinking"]
        for t in turns
    )
    return {
        "role": role,
        "tokens": total_tokens,
        "turns": len(turns),
        "modelUsage": dict(by_model),
        "tools": tools,
    }


def parse_claude_sessions(base_dir: Path | None = None) -> list[dict[str, Any]]:
    """Parse all local Claude Code sessions into normalized raw session records."""
    projects_dir = base_dir or (Path.home() / ".claude" / "projects")
    if not projects_dir.exists():
        return []

    sessions: list[dict[str, Any]] = []

    for proj_dir in sorted(projects_dir.iterdir()):
        if not proj_dir.is_dir():
            continue

        for jsonl_path in sorted(proj_dir.glob("*.jsonl")):
            records = _load_jsonl(jsonl_path)
            if not records:
                continue

            turns, tools = _extract_turns_and_tools(records)

            # Parse nested subagents/<agent>.jsonl for this session
            session_id = jsonl_path.stem
            subagent_dir = proj_dir / session_id / "subagents"
            subagents: list[dict[str, Any]] = []
            if subagent_dir.is_dir():
                for sub_file in sorted(subagent_dir.glob("*.jsonl")):
                    sub_data = _parse_subagent_file(sub_file)
                    if sub_data:
                        subagents.append(sub_data)
                        for tname, tcount in sub_data.get("tools", {}).items():
                            tools[tname] = tools.get(tname, 0) + tcount

            if not turns and not subagents:
                continue

            # Resolve cwd, custom title, first user prompt, and timestamps
            cwd = ""
            custom_title = ""
            first_user_prompt = ""
            timestamps: list[datetime] = []

            for rec in records:
                if not cwd and rec.get("cwd"):
                    cwd = str(rec["cwd"])
                if rec.get("type") == "custom-title" and rec.get("customTitle"):
                    custom_title = redact_text(str(rec["customTitle"]), max_len=72)
                if not first_user_prompt and rec.get("type") == "user":
                    first_user_prompt = _extract_user_text(rec)
                dt = parse_iso_local(rec.get("timestamp"))
                if dt:
                    timestamps.append(dt)

            if not timestamps:
                mtime = datetime.fromtimestamp(jsonl_path.stat().st_mtime).astimezone()
                timestamps.append(mtime)

            timestamps.sort()
            start_dt = timestamps[0]
            end_dt = timestamps[-1]
            duration_min = max(1, round((end_dt - start_dt).total_seconds() / 60))

            project = sanitize_project_name(cwd or proj_dir.name)
            title = custom_title or first_user_prompt or f"Claude Session {session_id[:8]}"

            # Aggregate model stats & switches in chronological order
            model_order: list[str] = []
            model_map: dict[str, dict[str, Any]] = {}
            model_switches = 0
            prev_model: str | None = None
            turn_points: list[dict[str, int]] = []

            for i, t in enumerate(turns, start=1):
                m_raw = t["model"]
                if prev_model is not None and m_raw != prev_model:
                    model_switches += 1
                prev_model = m_raw

                if m_raw not in model_map:
                    model_order.append(m_raw)
                    model_map[m_raw] = {
                        "rawName": m_raw,
                        "input": 0,
                        "output": 0,
                        "cached": 0,
                        "cacheWrite": 0,
                        "cacheWrite5m": 0,
                        "cacheWrite1h": 0,
                        "thinking": 0,
                        "turns": 0,
                    }
                mm = model_map[m_raw]
                mm["input"] += t["input"]
                mm["output"] += t["output"]
                mm["cached"] += t["cached"]
                mm["cacheWrite"] += t["cacheWrite"]
                mm["cacheWrite5m"] += t["cacheWrite5m"]
                mm["cacheWrite1h"] += t["cacheWrite1h"]
                mm["thinking"] += t["thinking"]
                mm["turns"] += 1

                ctx = t["input"] + t["cached"] + t["cacheWrite"]
                turn_points.append({"turn": i, "context": ctx, "output": t["output"]})

            models = [model_map[m] for m in model_order]

            sessions.append(
                {
                    "id": f"claude-{session_id[:12]}",
                    "rawId": session_id,
                    "provider": "claude",
                    "project": project,
                    "title": title,
                    "startedAt": start_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                    "date": start_dt.strftime("%Y-%m-%d"),
                    "hour": start_dt.hour,
                    "durationMin": duration_min,
                    "models": models,
                    "modelSwitches": model_switches,
                    "subagents": subagents,
                    "tools": tools,
                    "turnPoints": turn_points,
                }
            )

    return sessions
