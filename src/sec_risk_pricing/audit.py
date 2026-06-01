from __future__ import annotations

import re
import subprocess
from pathlib import Path

HIGH_RISK_PATTERNS = [
    re.compile(r"(?i)(api[_-]?key|registrationkey|userid)\s*[:=]\s*['\"]?[A-Za-z0-9_-]{20,}"),
    re.compile(r"[A-F0-9]{8}-[A-F0-9]{4}-[A-F0-9]{4}-[A-F0-9]{4}-[A-F0-9]{12}", re.I),
    re.compile(r"(?<![A-Za-z0-9])[A-Fa-f0-9]{32}(?![A-Za-z0-9])"),
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9]{40,}(?![A-Za-z0-9])"),
]


def tracked_files(root: Path) -> list[Path]:
    try:
        result = subprocess.run(
            ["git", "ls-files"],
            cwd=root,
            text=True,
            capture_output=True,
            check=True,
        )
    except Exception:
        return []
    return [root / line for line in result.stdout.splitlines() if line.strip()]


def scan_tracked_files(root: Path) -> list[tuple[str, int, str]]:
    findings: list[tuple[str, int, str]] = []
    files = tracked_files(root)
    if not files:
        files = [
            path
            for path in root.rglob("*")
            if path.is_file()
            and ".git" not in path.parts
            and path.suffix.lower() in {".py", ".md", ".toml", ".yml", ".yaml", ".txt", ".sh"}
        ]
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for line_no, line in enumerate(text.splitlines(), 1):
            for pattern in HIGH_RISK_PATTERNS:
                if pattern.search(line):
                    findings.append((str(path.relative_to(root)), line_no, "possible_secret"))
                    break
    return findings
