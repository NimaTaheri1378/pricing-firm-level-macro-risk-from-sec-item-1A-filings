from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from .pipeline import audit_public, bootstrap, full, git_init_if_needed, smoke
from .paths import project_root


def default_run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sec-risk")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("bootstrap")
    sub.add_parser("git-init")

    smoke_parser = sub.add_parser("smoke")
    smoke_parser.add_argument("--run-id", default=None)

    full_parser = sub.add_parser("full")
    full_parser.add_argument("--run-id", default=None)

    sub.add_parser("audit-public")

    args = parser.parse_args(argv)
    if args.command == "bootstrap":
        bootstrap()
        return 0
    if args.command == "git-init":
        git_init_if_needed(project_root())
        return 0
    if args.command == "smoke":
        result = smoke(args.run_id or default_run_id("smoke"))
        print(json.dumps({"status": "success", "run_id": result["run_id"]}, indent=2))
        return 0
    if args.command == "full":
        result = full(args.run_id or default_run_id("full"))
        print(json.dumps({"status": "success", "run_id": result["run_id"]}, indent=2))
        return 0
    if args.command == "audit-public":
        findings = audit_public()
        print(json.dumps({"status": "success" if not findings else "failed", "findings": findings}, indent=2))
        return 0 if not findings else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
