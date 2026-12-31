"""Generate a SHA-256 manifest.json for frozen dataset files.

Usage:
    python scripts/make_manifest.py --dir data/frozen --out data/frozen/manifest.json --version synth_v2
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.io_utils import sha256_file  # noqa: E402


def count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a SHA-256 dataset freeze manifest.")
    parser.add_argument("--dir", type=Path, required=True, help="Directory containing frozen data files.")
    parser.add_argument("--out", type=Path, required=True, help="Output manifest.json path.")
    parser.add_argument("--version", type=str, default="v2.0", help="Dataset version label.")
    args = parser.parse_args()

    target_dir = args.dir.resolve()
    out_path = args.out.resolve()
    if not target_dir.is_dir():
        print(f"[ERROR] Directory not found: {target_dir}")
        return 1

    if out_path.exists():
        raise FileExistsError(f"Manifest already exists. Use a new version: {out_path}")

    entries = []
    for file_path in sorted(target_dir.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.resolve() == out_path or file_path.suffix.lower() not in {".jsonl", ".json", ".csv", ".tsv"}:
            continue
        if file_path.name.endswith(".example.json"):
            continue
        rel_path = file_path.relative_to(ROOT).as_posix() if file_path.is_relative_to(ROOT) else file_path.name
        entries.append(
            {
                "path": rel_path,
                "size_bytes": file_path.stat().st_size,
                "num_lines": count_lines(file_path) if file_path.suffix.lower() in {".jsonl", ".csv", ".tsv"} else None,
                "sha256": sha256_file(file_path),
            }
        )

    manifest = {
        "dataset_version": args.version,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": entries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"[OK] Manifest written to {out_path} ({len(entries)} files hashed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
