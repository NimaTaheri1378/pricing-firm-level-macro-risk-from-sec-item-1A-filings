from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .paths import project_root


SECRET_KEYS = {
    "FRED_API_KEY",
    "BLS_API_KEY",
    "SEC_USER_AGENT",
    "BEA_API_USER_ID",
    "EIA_API_KEY",
}


def load_dotenv(path: Path | None = None) -> None:
    env_path = path or project_root() / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip().lstrip("\ufeff")
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


@dataclass(frozen=True)
class Settings:
    root: Path
    data: dict[str, Any]
    taxonomy: dict[str, Any]

    @property
    def sample_start(self) -> str:
        return self.data["project"]["sample_start"]

    @property
    def sample_end(self) -> str:
        return self.data["project"]["sample_end"]


def load_settings(root: Path | None = None) -> Settings:
    load_dotenv()
    root = root or project_root()
    return Settings(
        root=root,
        data=load_yaml(root / "configs" / "data.yml"),
        taxonomy=load_yaml(root / "configs" / "taxonomy.yml"),
    )


def secret_status() -> dict[str, bool]:
    load_dotenv()
    return {key: bool(os.environ.get(key)) for key in sorted(SECRET_KEYS)}


def require_secret(key: str) -> str:
    load_dotenv()
    value = os.environ.get(key)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {key}")
    return value
