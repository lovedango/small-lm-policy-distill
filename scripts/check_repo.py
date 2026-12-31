"""One-click pre-push guardian script for non-CS researchers.

Run before EVERY `git push`:
    python scripts/check_repo.py

Checks:
1. Secret & credential leaks (API keys, HuggingFace tokens, private keys, accidental .env).
2. Hardcoded personal user paths in source, configs and scripts.
3. Oversized files (> 5 MB) and banned weight/checkpoint extensions.
4. Private notes and billing artifacts.
5. Integrity of frozen manifests and data files.
Additional checks: code style via `ruff`.
Unit tests via `pytest`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "outputs",
    "checkpoints",
    "local_notes",
    "wandb",
}

BANNED_WEIGHT_EXTS = {
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".gguf",
    ".h5",
}

TEXT_EXTS = {
    ".py",
    ".yaml",
    ".yml",
    ".json",
    ".jsonl",
    ".csv",
    ".md",
    ".txt",
    ".toml",
    ".sh",
    ".ps1",
    ".bat",
    ".ini",
    ".example",
    ".ipynb",
}

SECRET_PATTERNS = [
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("OpenAI / API sk- key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub personal token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("Fine-grained GitHub token", re.compile(r"\bgithub_pat_[a-zA-Z0-9_]{20,}")),
    (
        "Credential assignment",
        re.compile(
            r"""(?im)^\s*["']?(?:hf_token|(?:[\w]+_)?api_key|password|access_token)["']?\s*[:=]\s*["']?[\w./+!@=-]{8,}"""
        ),
    ),
    ("Private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]

HARDCODED_PATH_PATTERNS = [
    ("Windows user absolute path", re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+", re.I)),
    ("Linux/macOS user absolute path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")),
]


MANIFESTS = {
    "synth_v2": "be1e20950d2e0a63a5aed6a17e321bc211ef3937e51e9b53f4348ac6112c3f07",
    "synth_v3": "a169e23438465316459e6ed8b5a2eee07f6be8397e89f8fce16472213acaf8a0",
}


def frozen_checksums(root: Path, version: str) -> dict[str, str]:
    """Pin the manifest itself and require a complete, unchanged JSONL inventory."""
    folder = root / "data/frozen" / version
    path = folder / "manifest.json"
    raw = path.read_text(encoding="utf-8")
    if hashlib.sha256(raw.encode()).hexdigest() != MANIFESTS[version]:
        raise ValueError(f"Changed frozen manifest: {version}")
    files = {r["path"]: r["sha256"] for r in json.loads(raw)["files"]}
    if set(files) != {p.relative_to(root).as_posix() for p in folder.rglob("*.jsonl")}:
        raise ValueError(f"Changed frozen inventory: {version}")
    for rel, digest in files.items():
        item = root / rel
        if item.is_symlink() or hashlib.sha256(item.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed frozen file: {rel}")
    return files


def _git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def iter_repo_files() -> list[Path]:
    """Inspect tracked and unignored files without walking ignored caches or checkpoints."""
    if (ROOT / ".git").exists():
        names = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
        return sorted(ROOT / os.fsdecode(n) for n in names.split(b"\0") if n)
    return sorted(
        p
        for p in ROOT.rglob("*")
        if p.is_file()
        and not SKIP_DIRS.intersection(p.relative_to(ROOT).parts)
        and (not p.name.startswith(".env") or p.name == ".env.example")
    )


def _inspect(rel: str, size: int, read_bytes) -> list[str]:
    path = PurePosixPath(rel.lower())
    issues = []
    if (
        path.name == ".env"
        or (path.name.startswith(".env.") and path.name != ".env.example")
        or path.suffix in {".key", ".pem", ".pfx"}
    ):
        return [f"[私密文件] {rel}"]
    if any(part in {"local_notes", "private_notes"} for part in path.parts) or re.search(
        r"(?:^|[/_.-])(?:billing|invoices?|receipts?|账单|充值)(?:[./_-]|$)", str(path)
    ):
        issues.append(f"[私人账单或笔记] {rel}")
    if path.suffix in BANNED_WEIGHT_EXTS or "outputs" in path.parts or "checkpoints" in path.parts:
        issues.append(f"[禁止上传权重或原始输出] {rel}")
    if size > MAX_FILE_BYTES:
        return [*issues, f"[文件过大 > 5 MiB] {rel}"]
    data = read_bytes()
    if b"\0" in data and path.suffix not in TEXT_EXTS:
        return issues
    try:
        content = data.decode("utf-8")
    except UnicodeDecodeError:
        if path.suffix in TEXT_EXTS:
            issues.append(f"[非 UTF-8 编码] {rel}")
        return issues
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(content):
            issues.append(f"[疑似密钥泄露: {label}] {rel}")
    if path.parts[0] in {"src", "configs", "scripts"}:
        for label, pattern in HARDCODED_PATH_PATTERNS:
            if pattern.search(content):
                issues.append(f"[写死本机绝对路径: {label}] {rel}")
    return issues


def check_files_and_secrets(files: list[Path]) -> list[str]:
    issues = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            issues.append(f"[无法检查链接] {rel}")
        elif path.is_file():
            issues.extend(_inspect(rel, path.stat().st_size, path.read_bytes))
    return issues


def check_staged() -> list[str]:
    """Also scan staged blobs if the working copy has since been changed or removed."""
    if not (ROOT / ".git").exists():
        return []
    issues = []
    for name in _git("diff", "--cached", "--no-renames", "--name-only", "-z").split(b"\0"):
        if not name:
            continue
        rel = os.fsdecode(name)
        if rel.startswith(tuple(f"data/frozen/{v}/" for v in MANIFESTS)):
            issues.append(f"[禁止覆盖已冻结版本] {rel}")
            continue
        if _git("ls-files", "--stage", "--", ":(literal)" + rel):
            size = int(_git("cat-file", "-s", ":" + rel))
            issues.extend(_inspect(rel, size, lambda rel=rel: _git("cat-file", "blob", ":" + rel)))
    return issues


def run_tool(module: str, args: list[str]) -> bool:
    if importlib.util.find_spec(module) is None:
        print(f"[FAIL] Missing {module}. Install requirements.txt")
        return False
    proc = subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT)
    print(f"[{'PASS' if not proc.returncode else 'FAIL'}] {module}", flush=True)
    return proc.returncode == 0


def main() -> int:
    print("=== Public GitHub Repo Pre-Push Check ===", flush=True)
    try:
        files = iter_repo_files()
        issues = check_files_and_secrets(files) + check_staged()
        for version in MANIFESTS:
            frozen_checksums(ROOT, version)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"[BLOCKED] Verification incomplete: {exc}")
        return 1
    if issues:
        for issue in sorted(set(issues)):
            print("[BLOCKED]", issue)
        return 1
    print(f"[PASS] 5 repository rules ({len(files)} paths, 2 frozen manifests)", flush=True)
    lint_ok = run_tool("ruff", ["check", "src", "scripts", "tests"])
    tests_ok = run_tool("pytest", ["-o", "addopts=", "-q"])
    if not lint_ok or not tests_ok:
        return 1
    print("[PASS] Repository checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
