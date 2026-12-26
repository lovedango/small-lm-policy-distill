"""One-click pre-push guardian script for non-CS researchers.

Run before EVERY `git push`:
    python scripts/check_repo.py

Checks:
1. Secret & credential leaks (API keys, HuggingFace tokens, private keys, accidental .env).
2. Hardcoded personal Windows/Linux home paths inside `src/` and `configs/`.
3. Oversized files (> 5 MB) and banned weight/checkpoint extensions.
4. Code style via `ruff` (if installed).
5. Unit tests via `pytest` (if installed).
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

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
    "runs",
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
}

SECRET_PATTERNS = [
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("OpenAI / API sk- key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub personal token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("Private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]

HARDCODED_PATH_PATTERNS = [
    ("Windows user absolute path", re.compile(r"[A-Za-z]:\\Users\\")),
    ("Linux/macOS user absolute path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")),
]


def iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file():
            files.append(path)
    return sorted(files)


def check_files_and_secrets(files: list[Path]) -> list[str]:
    issues: list[str] = []
    self_path = Path(__file__).resolve()

    for path in files:
        rel = path.relative_to(ROOT).as_posix()

        # 1. Accidental .env file (note: .env is gitignored, warn if present only if tracked; here check size/ext)
        if path.name == ".env":
            continue

        # 2. Banned model weight files
        if path.suffix.lower() in BANNED_WEIGHT_EXTS:
            issues.append(f"[禁止上传权重文件] {rel} (请移至 outputs/ 或 checkpoints/)")

        # 3. Oversized files
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            mb = size / (1024 * 1024)
            issues.append(f"[文件过大 > 5MB] {rel} ({mb:.1f} MB，请不要直接提交到 GitHub)")

        # 4. Text scan for secrets and hardcoded local paths
        if path.resolve() == self_path or path.suffix.lower() not in TEXT_EXTS:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            issues.append(f"[非 UTF-8 编码] {rel} (请转为 UTF-8 保存)")
            continue

        for label, pattern in SECRET_PATTERNS:
            if pattern.search(content):
                issues.append(f"[疑似密钥泄露: {label}] {rel} (请立刻移到 .env 中！)")

        if rel.startswith(("src/", "configs/", "scripts/")):
            for label, pattern in HARDCODED_PATH_PATTERNS:
                if pattern.search(content):
                    issues.append(f"[写死本机绝对路径: {label}] {rel} (请改为相对路径或 YAML 参数)")

    return issues


def run_optional_tool(cmd: list[str], label: str, *, python_module: str | None = None) -> tuple[bool, str]:
    if python_module:
        if importlib.util.find_spec(python_module) is None:
            return True, f"[SKIP] {label}: 未安装 `{python_module}`（建议 `pip install {python_module}`）"
        full_cmd = [sys.executable, "-m", python_module, *cmd]
    else:
        exe = shutil.which(cmd[0])
        if not exe:
            return True, f"[SKIP] {label}: 未安装 `{cmd[0]}`（建议 `pip install {cmd[0]}`）"
        full_cmd = [exe, *cmd[1:]]

    proc = subprocess.run(full_cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        detail = (proc.stdout + "\n" + proc.stderr).strip()
        return False, f"[FAIL] {label}:\n{detail}"
    return True, f"[PASS] {label}"


def main() -> int:
    print("=== Public GitHub Repo Pre-Push Check ===")
    files = iter_repo_files()
    issues = check_files_and_secrets(files)

    # Ensure `.env` is never accidentally git-tracked in a public repo
    if (ROOT / ".git").exists():
        tracked_env = subprocess.run(
            ["git", "ls-files", ".env"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if tracked_env.stdout.strip():
            issues.append("[致命泄露] `.env` 已被 Git 追踪！请立即运行 `git rm --cached .env` 并轮换密钥。")

    if issues:
        print(f"[FAIL] 发现 {len(issues)} 项仓库规范/安全问题：")
        for item in issues:
            print(f"  - {item}")
    else:
        print(f"[PASS] 安全与体积检查通过（共扫描 {len(files)} 个文件，无密钥、无大文件、无写死路径）")

    ruff_ok, ruff_msg = run_optional_tool(["ruff", "check", "src", "scripts", "tests"], "Ruff 代码规范检查")
    print(ruff_msg)

    pytest_ok, pytest_msg = run_optional_tool([], "Pytest 单元测试", python_module="pytest")
    print(pytest_msg)

    if issues or not ruff_ok or not pytest_ok:
        print("\n[BLOCKED] 请先修复上述问题，再执行 git push。")
        return 1

    print("\n[PASS] 所有检查通过！可以安全执行 git push。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
