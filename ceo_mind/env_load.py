"""Load project `.env` without requiring `python-dotenv` (optional dependency)."""

from __future__ import annotations

import os
from pathlib import Path


def _parse_env_file(path: Path) -> None:
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" not in s:
            continue
        key, _, val = s.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def load_project_env() -> None:
    root = Path(__file__).resolve().parent.parent
    path = root / ".env"
    try:
        from dotenv import load_dotenv

        load_dotenv(path)
    except ImportError:
        _parse_env_file(path)
