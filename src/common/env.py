"""Lightweight `.env` loader (runs before HuggingFace / datasets imports)."""

from __future__ import annotations

import os
from pathlib import Path

_LOADED = False


def load_project_env(repo_root: Path | None = None) -> bool:
    """Load key=value pairs from `<repo_root>/.env` into os.environ without overriding existing vars."""
    global _LOADED
    if _LOADED:
        return True
    root = repo_root or Path(__file__).resolve().parent.parent.parent
    env_path = root / ".env"
    if not env_path.is_file():
        _LOADED = True
        return False

    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_path, override=False)
    except ImportError:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val

    _LOADED = True
    return True
