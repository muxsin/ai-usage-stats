"""Privacy, secret-redaction, and XSS-safe serialization helpers."""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any
from urllib.parse import unquote, urlparse

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"sk-ant-[A-Za-z0-9_-]{12,}"), "[REDACTED_KEY]"),
    (re.compile(r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"AIza[0-9A-Za-z_-]{20,}"), "[REDACTED_KEY]"),
    (re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"), "[REDACTED_TOKEN]"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "[REDACTED_TOKEN]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"), "[REDACTED_TOKEN]"),
    (re.compile(r"Bearer\s+[A-Za-z0-9._~+/-]{12,}=*", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]*)?"), "[REDACTED_JWT]"),
    (re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@"), r"\1[REDACTED]@"),
    (re.compile(r"(?i)(?:api[_-]?key|token|secret|password)\s*[:=]\s*['\"]?[A-Za-z0-9._~+/-]{8,}['\"]?"), "[REDACTED_CREDENTIAL]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[email]"),
)

_LOCAL_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/Users/[^/\s\"'<>]+(?:/[^\s\"'<>]*)?"),
    re.compile(r"/home/[^/\s\"'<>]+(?:/[^\s\"'<>]*)?"),
    re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"'<>]+(?:\\[^\s\"'<>]*)?"),
)

_WORKTREE_RE = re.compile(r"--claude-worktrees-[^/\\]+$")


def _shorten_path_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    if "\\" in raw:
        parts = [p for p in PureWindowsPath(raw).parts if p not in ("\\", "/")]
    else:
        parts = [p for p in PurePosixPath(raw).parts if p != "/"]
    if len(parts) <= 2:
        return "~"
    return f".../{parts[-1]}"


def redact_text(text: str | None, max_len: int = 88) -> str:
    """Strip secrets, credentials, emails, and user home paths from short display strings."""
    if not text:
        return ""
    cleaned = str(text)
    cleaned = re.sub(r"<[^>]{1,80}>", " ", cleaned)
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    for path_pattern in _LOCAL_PATH_PATTERNS:
        cleaned = path_pattern.sub(_shorten_path_match, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if max_len > 0 and len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def sanitize_project_name(raw: str | None) -> str:
    """Normalize a workspace URI, filesystem path, or encoded Claude project dir into a safe repo name."""
    if not raw:
        return "Standalone"
    value = str(raw).strip()
    if not value or value == "outside-of-project":
        return "Standalone"

    if value.startswith("file://"):
        value = unquote(urlparse(value).path)

    # Handle Claude scratch workspaces or Library/Application Support temp folders
    lowered = value.lower()
    if "scratch-workspaces" in lowered or "application-support-claude" in lowered or "application support/claude" in lowered:
        return "Standalone"

    # Encoded Claude directory names start with '-' e.g. -Users-Name-Documents-coding-startups-halqa
    if value.startswith("-") and "/" not in value and "\\" not in value:
        base = _WORKTREE_RE.sub("", value)
        # Strip leading -Users-<username>-... prefix if present
        parts = [p for p in base.split("-") if p]
        if len(parts) >= 2 and parts[0].lower() in ("users", "home"):
            # Try to preserve multi-word repo names after known parent dirs
            markers = ("personal", "startups", "company", "projects", "repos", "work", "coding", "documents", "desktop")
            idx = -1
            for m in markers:
                for i, p in enumerate(parts):
                    if p.lower() == m:
                        idx = max(idx, i)
            if idx != -1 and idx + 1 < len(parts):
                name = "-".join(parts[idx + 1 :])
                return _sanitize_label(name) or "Standalone"
            return _sanitize_label(parts[-1]) or "Standalone"
        return _sanitize_label(base.strip("-")) or "Standalone"

    # Regular filesystem path
    if "\\" in value and "/" not in value:
        leaf = PureWindowsPath(value.rstrip("\\")).name
    else:
        leaf = PurePosixPath(value.rstrip("/")).name
    leaf = _WORKTREE_RE.sub("", leaf)
    return _sanitize_label(leaf) or "Standalone"


def _sanitize_label(label: str) -> str:
    label = redact_text(label, max_len=64)
    label = re.sub(r"[^A-Za-z0-9._ -]+", "-", label).strip(" -.")
    return label


def safe_json_for_script(data: Any) -> str:
    """Serialize JSON safely for direct embedding inside an HTML <script> block."""
    raw = json.dumps(data, ensure_ascii=False, indent=2)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
