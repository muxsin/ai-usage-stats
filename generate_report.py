#!/usr/bin/env python3
"""Generate a standalone offline AI Usage Report from local Gemini & Claude logs."""

from __future__ import annotations

import argparse
import re
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any

from analytics import analyze_sessions, load_pricing
from parsers.claude import parse_claude_sessions
from parsers.gemini import parse_gemini_sessions
from security import safe_json_for_script

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_TEMPLATE = REPO_ROOT / "templates" / "report-template.html"
DEFAULT_PRICING = REPO_ROOT / "pricing.json"
DEFAULT_OUT_DIR = REPO_ROOT / "generated-reports"

_DATA_BLOCK_RE = re.compile(
    r"/\*__REPORT_DATA_START__\*/.*?/\*__REPORT_DATA_END__\*/",
    re.DOTALL,
)

OWNER_INFO = {
    "name": "Muxsinjon Maxsudovich",
    "role": "Software Engineer · Tashkent, Uzbekistan",
    "website": "https://www.muxsinjon.uz",
    "devPage": "https://www.muxsinjon.uz/dev",
    "github": "https://github.com/muxsin",
}


def _parse_bound(raw: str | None, end_of_day: bool = False) -> datetime | None:
    if not raw:
        return None
    val = raw.strip()
    if len(val) == 10:
        val += "T23:59:59" if end_of_day else "T00:00:00"
    elif len(val) == 16:
        val += ":59" if end_of_day else ":00"
    return datetime.fromisoformat(val)


def _filter_by_date(
    sessions: list[dict[str, Any]],
    from_dt: datetime | None,
    to_dt: datetime | None,
) -> list[dict[str, Any]]:
    if not from_dt and not to_dt:
        return sessions
    out: list[dict[str, Any]] = []
    for s in sessions:
        s_dt = datetime.fromisoformat(s["startedAt"])
        if from_dt and s_dt < from_dt:
            continue
        if to_dt and s_dt > to_dt:
            continue
        out.append(s)
    return out


def inject_report_html(template_html: str, report_data: dict[str, Any]) -> str:
    """Replace the template mock REPORT_DATA block with escaped live JSON."""
    if not _DATA_BLOCK_RE.search(template_html):
        raise ValueError("Template is missing /*__REPORT_DATA_START__*/ ... /*__REPORT_DATA_END__*/ markers.")

    payload = safe_json_for_script(report_data)
    replacement = f"/*__REPORT_DATA_START__*/\nconst REPORT_DATA = {payload};\n/*__REPORT_DATA_END__*/"
    rendered = _DATA_BLOCK_RE.sub(lambda _: replacement, template_html, count=1)
    date_label = report_data["generatedAt"].split(" ")[0]
    rendered = re.sub(
        r"<title>.*?</title>",
        f"<title>AI Usage Report — {date_label}</title>",
        rendered,
        count=1,
    )
    return rendered


def generate_report(
    only: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    out_dir: Path | None = None,
    pricing_path: Path | None = None,
    template_path: Path | None = None,
    claude_dir: Path | None = None,
    gemini_dir: Path | None = None,
    now: datetime | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Parse local logs, run analytics, and write report-{date}-{time}.html."""
    current = now or datetime.now()
    pricing = load_pricing(pricing_path or DEFAULT_PRICING)

    raw_sessions: list[dict[str, Any]] = []
    if only in (None, "gemini"):
        raw_sessions.extend(parse_gemini_sessions(gemini_dir))
    if only in (None, "claude"):
        raw_sessions.extend(parse_claude_sessions(claude_dir))

    sessions = analyze_sessions(raw_sessions, pricing)
    from_dt = _parse_bound(date_from, end_of_day=False)
    to_dt = _parse_bound(date_to, end_of_day=True)
    sessions = _filter_by_date(sessions, from_dt, to_dt)

    target_dir = (out_dir or DEFAULT_OUT_DIR).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    stamp_date = current.strftime("%Y-%m-%d")
    stamp_time = current.strftime("%H%M%S")
    file_name = f"report-{stamp_date}-{stamp_time}.html"
    output_path = target_dir / file_name

    report_data = {
        "generatedAt": current.strftime("%Y-%m-%d %H:%M:%S"),
        "fileName": file_name,
        "owner": OWNER_INFO,
        "sessions": sessions,
    }

    tpl_html = (template_path or DEFAULT_TEMPLATE).read_text(encoding="utf-8")
    final_html = inject_report_html(tpl_html, report_data)
    output_path.write_text(final_html, encoding="utf-8")
    return output_path, report_data


def _summarize(report_data: dict[str, Any]) -> tuple[int, int, float, float]:
    sessions = report_data["sessions"]
    total_tokens = 0
    total_cost = 0.0
    total_saved = 0.0
    for s in sessions:
        for m in s["models"]:
            total_tokens += m["input"] + m["output"] + m["cached"] + m.get("cacheWrite", 0) + m["thinking"]
            total_cost += m["cost"]
        for sa in s.get("subagents", []):
            total_tokens += sa["tokens"]
            total_cost += sa["cost"]
        total_saved += s.get("cacheSaved", 0.0)
    return len(sessions), total_tokens, total_cost, total_saved


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate standalone AI Usage HTML report.")
    parser.add_argument("--only", choices=["gemini", "claude"], help="Include only one provider.")
    parser.add_argument("--from", dest="date_from", help="Start date/time (YYYY-MM-DD or YYYY-MM-DDTHH:MM).")
    parser.add_argument("--to", dest="date_to", help="End date/time (YYYY-MM-DD or YYYY-MM-DDTHH:MM).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output folder (default: ./generated-reports).")
    parser.add_argument("--pricing", type=Path, default=DEFAULT_PRICING, help="Path to pricing.json.")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE, help="Path to HTML template.")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open the report in browser.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    output_path, report_data = generate_report(
        only=args.only,
        date_from=args.date_from,
        date_to=args.date_to,
        out_dir=args.out,
        pricing_path=args.pricing,
        template_path=args.template,
    )
    count, tokens, cost, saved = _summarize(report_data)
    print(f"Report generated: {output_path}")
    print(f"Sessions: {count} | Tokens: {tokens:,} | Est. Cost: ${cost:.2f} | Cache Saved: ~${saved:.2f}")
    if not args.no_open:
        webbrowser.open(output_path.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
