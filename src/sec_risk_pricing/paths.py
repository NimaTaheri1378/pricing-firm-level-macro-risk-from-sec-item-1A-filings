from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    env_root = os.environ.get("SEC_RISK_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path.cwd().resolve()


def ensure_project_dirs(root: Path | None = None) -> dict[str, Path]:
    root = root or project_root()
    dirs = {
        "configs": root / "configs",
        "data": root / "data",
        "logs": root / "logs",
        "artifacts": root / "artifacts",
        "manifests": root / "manifests",
        "figures": root / "docs" / "figures",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def run_dir(run_id: str, root: Path | None = None) -> Path:
    dirs = ensure_project_dirs(root)
    path = dirs["logs"] / "runs" / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path
