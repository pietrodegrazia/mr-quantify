"""Lightweight YAML config loader. No external schema framework, just a typed dict."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text()
    return yaml.safe_load(text)


def resolve_camus_root(cfg: dict[str, Any], config_path: str | Path) -> Path:
    """Allow camus_root to be relative to the config file location."""
    raw = Path(cfg["data"]["camus_root"])
    if raw.is_absolute():
        return raw
    base = Path(config_path).resolve().parent
    return (base / raw).resolve()
