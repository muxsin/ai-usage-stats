# AI Usage Stats

Single-command local analytics generator for **Gemini (Antigravity Desktop)** and **Claude (Claude Code)** usage.

Generates a standalone, offline interactive HTML report (`generated-reports/report-{YYYY-MM-DD}-{HHMMSS}.html`) with:
- Provider tabs (`All`, `Gemini`, `Claude`)
- Sidebar project filter & session deep-dive view
- `All Time`, `30D`, `7D`, and exact `Custom` date & time range filtering
- Token composition (`cached`, `cacheWrite`, `input`, `subagents`, `thinking`, `output`), cost & cache savings, model breakdown, task categorization, tool usage, 24h peak hours heatmap, and auto waste flags
- Embedded [`muxsinjon.uz/dev`](https://www.muxsinjon.uz/dev) webview page

## Quick Start

```bash
python3 generate_report.py
```

By default, this scans `~/.gemini/antigravity` and `~/.claude/projects`, writes `generated-reports/report-{YYYY-MM-DD}-{HHMMSS}.html`, and opens it in your default browser.

### CLI Options

```bash
python3 generate_report.py --no-open
python3 generate_report.py --only claude
python3 generate_report.py --only gemini --from 2026-11-25 --to 2026-12-01
python3 generate_report.py --out ./generated-reports
```

- `--only gemini|claude` — include only one provider
- `--from YYYY-MM-DD` / `--to YYYY-MM-DD` — filter sessions (supports `YYYY-MM-DDTHH:MM`)
- `--out <dir>` — output directory (default: `./generated-reports`)
- `--pricing <path>` — custom pricing table (default: `./pricing.json`)
- `--no-open` — skip auto-opening the HTML file

## Customizing Pricing

Edit [`pricing.json`](./pricing.json) (USD per 1M tokens) to match your API tier or rates.

## Security & Privacy

- **Zero raw prompt/response dumps**: only aggregated counters, timestamps, model names, tool names, normalized repo names, and sanitized short titles are exported.
- **Automatic redaction**: API keys, bearer/JWT tokens, credentialed URLs, emails, and `/Users/<user>/...` paths are stripped before serialization (`security.py`).
- **XSS-hardened HTML**: all dynamic fields are HTML-escaped, inline `onclick` string interpolation is avoided, and JSON payloads escape `<`, `>`, and `&`.
- **Gitignored outputs**: `generated-reports/` and secret files are excluded in `.gitignore`.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## Owner

**Muxsinjon Maxsudovich** — Software Engineer (Tashkent, Uzbekistan)  
- Website: [muxsinjon.uz](https://www.muxsinjon.uz)
- Dev Page: [muxsinjon.uz/dev](https://www.muxsinjon.uz/dev)
- GitHub: [@muxsin](https://github.com/muxsin)
