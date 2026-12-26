"""Top-level package for small-lm-policy-distill.

Automatically loads local `.env` (if present) before any HuggingFace / transformers import
so `HF_TOKEN` and `HF_ENDPOINT` work reliably on cloud Linux GPU instances.
"""

from __future__ import annotations

from src.common.env import load_project_env

load_project_env()
