"""Cross-platform (Windows & Linux) UTF-8 I/O and SHA-256 hashing helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def ensure_new_run(out_dir: Path) -> None:
    """Refuse to reuse a run directory, including partially written results."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {out_dir}")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dictionaries."""
    file_path = Path(path)
    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                records.append(json.loads(text))
            except json.JSONDecodeError as err:
                raise ValueError(f"Invalid JSON at {file_path}:{line_no}: {err}") from err
    return records


def training_rows(path: Path, *, stage: str) -> list[dict[str, Any]]:
    """Reject duplicate IDs and known held-out or other-stage splits before sampling."""
    rows = [r for r in read_jsonl(path) if r.get("condition", "q_only") == "q_only"]
    ids = {str(r["question_id"]).strip() for r in rows if r.get("question_id") is not None}
    if not rows or "" in ids or len(ids) != len(rows):
        raise ValueError(f"Expected nonempty, unique q_only question IDs in {path}")
    held_out = {
        "test",
        "test_id",
        "test_ood",
        "valid",
        "pilot",
        "gsm8k_test",
        "gsm8k_prefix",
        "svamp_test",
    }
    held_out.add("rlvr_train" if stage == "train" else "train")
    if any(r.get("split") in held_out for r in rows):
        raise ValueError(f"Evaluation splits or other-stage data cannot be used for {stage}")
    return rows


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> Path:
    """Write an iterable of dictionaries to a UTF-8 JSONL file."""
    file_path = Path(path)
    if (file_path.parent / "manifest.json").exists() and file_path.exists():
        raise FileExistsError(f"Cannot overwrite a frozen file: {file_path}")
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return file_path


def sha256_file(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
