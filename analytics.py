"""Cost, cache-savings, categorization, downsampling, and waste-flag analytics."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_DEFAULT_PRICING_PATH = Path(__file__).resolve().parent / "pricing.json"


def load_pricing(pricing_path: Path | None = None) -> dict[str, Any]:
    path = pricing_path or _DEFAULT_PRICING_PATH
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _match_model_pricing(raw_name: str, provider: str, pricing: dict[str, Any]) -> dict[str, Any]:
    lower = raw_name.lower()
    models = pricing.get("models") or {}
    # Match longest prefix/substring first so specific entries win
    for key in sorted(models.keys(), key=len, reverse=True):
        if key in lower:
            return models[key]
    defaults = pricing.get("defaults") or {}
    return defaults.get(provider, {"input": 1.0, "output": 5.0, "cache_read": 0.1, "thinking": 5.0})


def format_model_name(raw_name: str, provider: str) -> str:
    """Convert raw model IDs into clean human-readable display names."""
    lower = raw_name.lower().strip()
    if provider == "gemini":
        m = re.match(r"^gemini-(\d+(?:\.\d+)?)-([a-z0-9-]+)$", lower)
        if m:
            ver, rest = m.group(1), m.group(2)
            parts = [p for p in rest.split("-") if p]
            family = parts[0].capitalize()
            variant = " ".join(p.capitalize() for p in parts[1:])
            return f"Gemini {ver} {family}" + (f" ({variant})" if variant else "")
        return raw_name.replace("-", " ").title()

    if provider == "claude":
        # e.g. claude-sonnet-5-5 or claude-3-5-sonnet-20241022
        m_new = re.match(r"^claude-([a-z]+)-(\d+)-(\d+)(?:-\d{8})?$", lower)
        if m_new:
            family, maj, min_v = m_new.group(1).capitalize(), m_new.group(2), m_new.group(3)
            return f"Claude {maj}.{min_v} {family}"
        m_old = re.match(r"^claude-(\d+)-(\d+)-([a-z]+)(?:-\d{8})?$", lower)
        if m_old:
            maj, min_v, family = m_old.group(1), m_old.group(2), m_old.group(3).capitalize()
            return f"Claude {maj}.{min_v} {family}"
        return raw_name.replace("-", " ").title()

    return raw_name


def compute_usage_cost(usage: dict[str, Any], provider: str, raw_model: str, pricing: dict[str, Any]) -> tuple[float, float]:
    """Return (cost_usd, cache_saved_usd) for a single model usage bucket."""
    rates = _match_model_pricing(raw_model, provider, pricing)
    in_rate = float(rates.get("input", 1.0))
    out_rate = float(rates.get("output", 5.0))
    cr_rate = float(rates.get("cache_read", in_rate * 0.1))
    cc5_rate = float(rates.get("cache_creation_5m", in_rate * 1.25))
    cc1_rate = float(rates.get("cache_creation_1h", in_rate * 2.0))
    think_rate = float(rates.get("thinking", out_rate))

    inp = int(usage.get("input", 0))
    out = int(usage.get("output", 0))
    cached = int(usage.get("cached", 0))
    cw5 = int(usage.get("cacheWrite5m", 0))
    cw1 = int(usage.get("cacheWrite1h", 0))
    cw_total = int(usage.get("cacheWrite", 0))
    if cw_total and (cw5 + cw1) == 0:
        cw5 = cw_total

    extra_thinking = 0 if usage.get("thinkingIncludedInOutput") else int(usage.get("thinking", 0))

    cost = (
        inp * in_rate
        + out * out_rate
        + cached * cr_rate
        + cw5 * cc5_rate
        + cw1 * cc1_rate
        + extra_thinking * think_rate
    ) / 1_000_000.0

    saved = max(0.0, (cached * max(0.0, in_rate - cr_rate)) / 1_000_000.0)
    return round(cost, 4), round(saved, 4)


def classify_session(title: str, tools: dict[str, int]) -> str:
    """Classify a session into a task category using sanitized title and tool mix."""
    low = title.lower()
    if any(k in low for k in ("optimi", "perf", "token", "cache", "lcp", "memory", "speed", "bundle")):
        return "Optimization"
    if any(k in low for k in ("plan", "spec", "architect", "roadmap", "design", "audit", "handoff")):
        return "Planning"
    if any(k in low for k in ("fix", "bug", "debug", "error", "crash", "stutter", "fail", "issue", "broken")):
        return "Debugging"
    if any(k in low for k in ("refactor", "clean", "cleanup", "rename", "split", "migrat", "reorg")):
        return "Refactoring"
    if any(k in low for k in ("research", "guide", "explain", "what is", "how to", "compare", "explore")):
        return "Research"

    edit_calls = sum(tools.get(k, 0) for k in ("edit_file", "write_file", "Edit", "Write", "MultiEdit", "NotebookEdit"))
    search_calls = sum(tools.get(k, 0) for k in ("search_web", "read_file", "Read", "Grep", "Glob", "grep_search"))
    if edit_calls == 0 and search_calls > 0:
        return "Research"
    if edit_calls > 0 or any(k in low for k in ("add", "build", "create", "implement", "feat", "setup", "init", "update")):
        return "Coding"
    return "General"


def downsample_turns(points: list[dict[str, int]], max_points: int = 12) -> list[dict[str, int]]:
    """Downsample turn history while preserving first, peak-context, and final turns."""
    n = len(points)
    if n <= max_points:
        return points
    peak_idx = max(range(n), key=lambda i: points[i]["context"])
    indices = {0, peak_idx, n - 1}
    step = (n - 1) / (max_points - 1)
    for k in range(max_points):
        indices.add(round(k * step))
    return [points[i] for i in sorted(indices)]


def _fmt_compact(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def detect_flags(
    models: list[dict[str, Any]],
    tools: dict[str, int],
    turn_history: list[dict[str, int]],
    cache_saved: float,
) -> list[dict[str, str]]:
    """Generate actionable efficiency and waste insights for a session."""
    flags: list[dict[str, str]] = []
    total_input = sum(m["input"] for m in models)
    total_cached = sum(m["cached"] for m in models)
    total_turns = sum(m["turns"] for m in models)
    max_ctx = max((t["context"] for t in turn_history), default=0)
    cache_denom = total_input + total_cached
    cache_rate = (total_cached / cache_denom * 100.0) if cache_denom > 0 else 0.0

    if max_ctx >= 250_000:
        flags.append(
            {
                "level": "danger",
                "title": f"Context grew past {_fmt_compact(max_ctx)} tokens",
                "desc": "Consider running /compact earlier to cut repeated context input cost.",
            }
        )

    total_model_tokens = sum(m["input"] + m["output"] + m["cached"] for m in models)
    heavy_tokens = sum(
        m["input"] + m["output"] + m["cached"]
        for m in models
        if any(tag in m["name"].lower() for tag in ("opus", "carbon"))
    )
    if total_model_tokens > 0 and (heavy_tokens / total_model_tokens) >= 0.6 and total_turns >= 15:
        flags.append(
            {
                "level": "danger",
                "title": "Heavy top-tier model usage",
                "desc": "High-cost flagship model handled 60%+ of a long session; Sonnet/Neon could trim cost.",
            }
        )

    if total_turns >= 6 and cache_denom > 0 and cache_rate < 40.0:
        flags.append(
            {
                "level": "warn",
                "title": f"Low cache hit rate ({cache_rate:.0f}%)",
                "desc": "Frequent context resets or tool churn reduced prompt-cache reuse.",
            }
        )

    shell_runs = tools.get("Bash", 0) + tools.get("run_command", 0)
    if shell_runs >= 20:
        flags.append(
            {
                "level": "warn",
                "title": f"{shell_runs} shell command runs",
                "desc": "Filtering verbose CLI output (head/tail) can avoid bloating context.",
            }
        )

    if total_turns >= 4 and cache_rate >= 70.0 and cache_saved >= 0.05:
        flags.append(
            {
                "level": "good",
                "title": f"Strong cache hit rate ({cache_rate:.0f}%)",
                "desc": f"Prompt caching saved an estimated ${cache_saved:.2f} in this session.",
            }
        )
    elif 4 <= total_turns <= 14 and max_ctx < 100_000 and cache_rate >= 50.0:
        flags.append(
            {
                "level": "good",
                "title": "Clean & compact session",
                "desc": "Controlled context growth with healthy prompt-cache reuse.",
            }
        )

    return flags


def analyze_sessions(
    raw_sessions: list[dict[str, Any]],
    pricing: dict[str, Any],
) -> list[dict[str, Any]]:
    """Enrich raw parsed sessions with costs, cache savings, categories, and flags."""
    enriched: list[dict[str, Any]] = []

    for raw in raw_sessions:
        provider = raw["provider"]
        models_out: list[dict[str, Any]] = []
        session_cache_saved = 0.0

        for m in raw.get("models", []):
            raw_name = m["rawName"]
            cost, saved = compute_usage_cost(m, provider, raw_name, pricing)
            session_cache_saved += saved
            models_out.append(
                {
                    "name": format_model_name(raw_name, provider),
                    "input": m["input"],
                    "output": m["output"],
                    "cached": m["cached"],
                    "cacheWrite": m.get("cacheWrite", 0),
                    "thinking": m.get("thinking", 0),
                    "cost": round(cost, 4),
                    "cacheSaved": round(saved, 4),
                    "turns": m["turns"],
                }
            )

        subagents_out: list[dict[str, Any]] = []
        for sa in raw.get("subagents", []):
            sa_cost = 0.0
            sa_saved = 0.0
            for raw_m, u in (sa.get("modelUsage") or {}).items():
                c, s = compute_usage_cost(u, provider, raw_m, pricing)
                sa_cost += c
                sa_saved += s
            session_cache_saved += sa_saved
            subagents_out.append(
                {
                    "role": sa["role"],
                    "tokens": sa["tokens"],
                    "cost": round(sa_cost, 4),
                }
            )

        turn_history = downsample_turns(raw.get("turnPoints", []))
        tools = raw.get("tools", {})
        category = classify_session(raw["title"], tools)
        flags = detect_flags(models_out, tools, turn_history, session_cache_saved)

        enriched.append(
            {
                "id": raw["id"],
                "provider": provider,
                "project": raw["project"],
                "title": raw["title"],
                "startedAt": raw["startedAt"],
                "date": raw["date"],
                "hour": raw["hour"],
                "durationMin": raw["durationMin"],
                "category": category,
                "cacheSaved": round(session_cache_saved, 4),
                "models": models_out,
                "modelSwitches": raw.get("modelSwitches", 0),
                "subagents": subagents_out,
                "tools": tools,
                "turnHistory": turn_history,
                "flags": flags,
            }
        )

    enriched.sort(key=lambda s: s["startedAt"], reverse=True)
    return enriched
