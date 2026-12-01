"""Parser for local Gemini / Antigravity Desktop session logs (~/.gemini/antigravity)."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from parsers.claude import parse_iso_local
from security import redact_text, sanitize_project_name

_USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_PBTXT_TITLE_RE = re.compile(r'title:"((?:[^"\\]|\\.)*)"')
_PBTXT_SIDE_ID_RE = re.compile(r'side_question_cascade_ids:"([^"]+)"')
_PBTXT_SIDE_TITLE_RE = re.compile(r'key:"([^"]+)"\s+value:"((?:[^"\\]|\\.)*)"')
_PATH_IN_ARGS_RE = re.compile(r"(?:/Users|/home)/[^/\s\"']+/[^\s\"']+")


def _load_db_metadata(ag_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Read conversation titles, workspace URIs, and parent links from conversation_summaries.db."""
    meta: dict[str, dict[str, Any]] = {}
    parents: dict[str, str] = {}
    db_path = ag_dir / "conversation_summaries.db"
    if not db_path.exists():
        return meta, parents

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
    except sqlite3.Error:
        return meta, parents

    try:
        cur = conn.cursor()
        try:
            rows = cur.execute(
                "SELECT conversation_id, title, workspace_uris, project_id, parent_conversation_id, agent_name "
                "FROM conversation_summaries"
            ).fetchall()
            for cid, title, ws_uris, proj_id, parent_cid, agent_name in rows:
                workspaces: list[str] = []
                if ws_uris:
                    try:
                        parsed = json.loads(ws_uris)
                        if isinstance(parsed, list):
                            workspaces = [str(x) for x in parsed if x]
                    except json.JSONDecodeError:
                        workspaces = [ws_uris]
                meta[str(cid)] = {
                    "title": str(title or "").strip(),
                    "workspaces": workspaces,
                    "project_id": str(proj_id or "").strip(),
                    "parent_id": str(parent_cid or "").strip(),
                    "agent_name": str(agent_name or "").strip(),
                }
                if parent_cid:
                    parents[str(cid)] = str(parent_cid)
        except sqlite3.Error:
            pass

        try:
            for cid, pid in cur.execute("SELECT conversation_id, parent_id FROM conversation_parents").fetchall():
                if cid and pid:
                    parents[str(cid)] = str(pid)
        except sqlite3.Error:
            pass
    finally:
        conn.close()

    return meta, parents


def _load_annotations(ag_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Read titles and side-question parent mappings from annotations/*.pbtxt."""
    titles: dict[str, str] = {}
    side_parents: dict[str, str] = {}
    ann_dir = ag_dir / "annotations"
    if not ann_dir.is_dir():
        return titles, side_parents

    for pbtxt in ann_dir.glob("*.pbtxt"):
        cid = pbtxt.stem
        try:
            content = pbtxt.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        m_title = _PBTXT_TITLE_RE.search(content)
        if m_title:
            titles[cid] = m_title.group(1).encode("utf-8").decode("unicode_escape", errors="replace")
        for side_id in _PBTXT_SIDE_ID_RE.findall(content):
            side_parents[side_id] = cid
        for k, v in _PBTXT_SIDE_TITLE_RE.findall(content):
            if k not in titles:
                titles[k] = v

    return titles, side_parents


def _extract_user_title(entry: dict[str, Any]) -> str:
    raw = str(entry.get("content") or "")
    m = _USER_REQ_RE.search(raw)
    text = m.group(1) if m else raw
    # Skip huge handoff/markdown headers if a concise line exists
    for line in text.splitlines():
        clean = line.strip().lstrip("#*- ").strip()
        if clean and not clean.startswith("http"):
            return redact_text(clean, max_len=72)
    return redact_text(text, max_len=72)


def _infer_project_from_tools(entries: list[dict[str, Any]]) -> str:
    """Fallback project inference from file paths used in tool_calls."""
    candidates: dict[str, int] = defaultdict(int)
    for entry in entries:
        for tc in entry.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            args = tc.get("args")
            if not isinstance(args, dict):
                continue
            blob = " ".join(str(v) for v in args.values())
            for path_str in _PATH_IN_ARGS_RE.findall(blob):
                if "/.gemini/" in path_str or "/.claude/" in path_str:
                    continue
                parts = [p for p in path_str.split("/") if p]
                # Prefer repo root segment after coding/personal/startups/company/projects
                for marker in ("personal", "startups", "company", "projects", "repos"):
                    if marker in parts:
                        idx = parts.index(marker)
                        if idx + 1 < len(parts):
                            candidates[parts[idx + 1]] += 1
                            break
                else:
                    if len(parts) >= 4:
                        candidates[parts[3]] += 1
    if not candidates:
        return "Standalone"
    best = max(candidates.items(), key=lambda item: item[1])[0]
    return sanitize_project_name(best)


def _clean_arg_value(val: Any) -> str:
    s = str(val or "").strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s


def _parse_single_transcript(transcript_path: Path) -> dict[str, Any] | None:
    cid = transcript_path.parent.parent.parent.name
    entries: list[dict[str, Any]] = []
    try:
        with transcript_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        entries.append(obj)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return None

    if not entries:
        return None

    tools: dict[str, int] = defaultdict(int)
    subagent_roles: list[str] = []
    timestamps: list[datetime] = []
    first_user_title = ""

    model_order: list[str] = []
    model_map: dict[str, dict[str, Any]] = {}
    model_switches = 0
    prev_model: str | None = None
    turn_points: list[dict[str, int]] = []
    turn_num = 0

    for entry in entries:
        dt = parse_iso_local(entry.get("created_at"))
        if dt:
            timestamps.append(dt)

        if not first_user_title and entry.get("source") == "USER_EXPLICIT":
            first_user_title = _extract_user_title(entry)

        for tc in entry.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            tname = str(tc.get("name") or "").strip()
            if tname:
                tools[tname] += 1
                if tname == "invoke_subagent":
                    args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                    role = redact_text(_clean_arg_value(args.get("Role") or args.get("TypeName") or "Subagent"), max_len=48)
                    if role:
                        subagent_roles.append(role)

        model_raw = str(entry.get("model") or "").strip()
        in_tok = int(entry.get("input_tokens") or 0)
        out_tok = int(entry.get("output_tokens") or 0)
        cache_tok = int(entry.get("cache_read_tokens") or 0)

        if not model_raw or (in_tok == 0 and out_tok == 0 and cache_tok == 0):
            continue

        turn_num += 1
        thinking_val = entry.get("thinking")
        if isinstance(thinking_val, int):
            think_tok = max(0, thinking_val)
        elif isinstance(thinking_val, str) and thinking_val:
            think_tok = max(1, len(thinking_val) // 4)
        else:
            think_tok = 0

        if prev_model is not None and model_raw != prev_model:
            model_switches += 1
        prev_model = model_raw

        if model_raw not in model_map:
            model_order.append(model_raw)
            model_map[model_raw] = {
                "rawName": model_raw,
                "input": 0,
                "output": 0,
                "cached": 0,
                "cacheWrite": 0,
                "cacheWrite5m": 0,
                "cacheWrite1h": 0,
                "thinking": 0,
                "thinkingIncludedInOutput": True,
                "turns": 0,
            }
        mm = model_map[model_raw]
        mm["input"] += in_tok
        mm["output"] += out_tok
        mm["cached"] += cache_tok
        mm["thinking"] += think_tok
        mm["turns"] += 1

        turn_points.append({"turn": turn_num, "context": in_tok + cache_tok, "output": out_tok})

    if not turn_points:
        return None

    if not timestamps:
        timestamps.append(datetime.fromtimestamp(transcript_path.stat().st_mtime).astimezone())
    timestamps.sort()
    start_dt = timestamps[0]
    end_dt = timestamps[-1]
    duration_min = max(1, round((end_dt - start_dt).total_seconds() / 60))

    return {
        "cid": cid,
        "entries": entries,
        "firstUserTitle": first_user_title,
        "startedAt": start_dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "date": start_dt.strftime("%Y-%m-%d"),
        "hour": start_dt.hour,
        "durationMin": duration_min,
        "models": [model_map[m] for m in model_order],
        "modelSwitches": model_switches,
        "tools": dict(tools),
        "turnPoints": turn_points,
        "subagentRoles": subagent_roles,
    }


def parse_gemini_sessions(base_dir: Path | None = None) -> list[dict[str, Any]]:
    """Parse all local Antigravity Gemini sessions and roll up child subagents."""
    ag_dir = base_dir or (Path.home() / ".gemini" / "antigravity")
    brain_dir = ag_dir / "brain"
    if not brain_dir.is_dir():
        return []

    db_meta, db_parents = _load_db_metadata(ag_dir)
    ann_titles, ann_side_parents = _load_annotations(ag_dir)

    parent_map: dict[str, str] = {}
    parent_map.update(ann_side_parents)
    parent_map.update(db_parents)

    raw_by_cid: dict[str, dict[str, Any]] = {}
    for transcript_path in sorted(brain_dir.glob("*/.system_generated/logs/transcript.jsonl")):
        parsed = _parse_single_transcript(transcript_path)
        if parsed:
            raw_by_cid[parsed["cid"]] = parsed

    # Identify child conversations whose parent is also present
    children_by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    child_cids: set[str] = set()
    for cid, data in raw_by_cid.items():
        pid = parent_map.get(cid)
        if pid and pid in raw_by_cid and pid != cid:
            children_by_parent[pid].append(data)
            child_cids.add(cid)

    sessions: list[dict[str, Any]] = []
    for cid, data in raw_by_cid.items():
        if cid in child_cids:
            continue

        meta = db_meta.get(cid, {})
        raw_title = ann_titles.get(cid) or meta.get("title") or data["firstUserTitle"] or f"Gemini Session {cid[:8]}"
        title = redact_text(raw_title, max_len=72) or f"Gemini Session {cid[:8]}"

        workspaces = meta.get("workspaces") or []
        if workspaces:
            project = sanitize_project_name(workspaces[0])
        elif meta.get("project_id") == "outside-of-project":
            project = "Standalone"
        else:
            project = _infer_project_from_tools(data["entries"])

        subagents: list[dict[str, Any]] = []
        tools = dict(data["tools"])
        children = children_by_parent.get(cid, [])
        for idx, child in enumerate(children):
            c_meta = db_meta.get(child["cid"], {})
            fallback_role = data["subagentRoles"][idx] if idx < len(data["subagentRoles"]) else "Subagent"
            role = redact_text(
                ann_titles.get(child["cid"]) or c_meta.get("agent_name") or c_meta.get("title") or fallback_role,
                max_len=48,
            ) or "Subagent"

            model_usage: dict[str, dict[str, int]] = {}
            total_tok = 0
            total_turns = 0
            for m in child["models"]:
                model_usage[m["rawName"]] = {
                    "input": m["input"],
                    "output": m["output"],
                    "cached": m["cached"],
                    "cacheWrite": 0,
                    "cacheWrite5m": 0,
                    "cacheWrite1h": 0,
                    "thinking": m["thinking"],
                    "thinkingIncludedInOutput": True,
                    "turns": m["turns"],
                }
                total_tok += m["input"] + m["output"] + m["cached"]
                total_turns += m["turns"]

            subagents.append(
                {
                    "role": role,
                    "tokens": total_tok,
                    "turns": total_turns,
                    "modelUsage": model_usage,
                    "tools": child["tools"],
                }
            )
            for tname, tcount in child["tools"].items():
                tools[tname] = tools.get(tname, 0) + tcount

        sessions.append(
            {
                "id": f"gemini-{cid[:12]}",
                "rawId": cid,
                "provider": "gemini",
                "project": project,
                "title": title,
                "startedAt": data["startedAt"],
                "date": data["date"],
                "hour": data["hour"],
                "durationMin": data["durationMin"],
                "models": data["models"],
                "modelSwitches": data["modelSwitches"],
                "subagents": subagents,
                "tools": tools,
                "turnPoints": data["turnPoints"],
            }
        )

    return sessions
