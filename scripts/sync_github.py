"""One-click safe GitHub cloud sync script for non-CS researchers.

Automatically performs:
1. Full pre-push guardian check (`scripts/check_repo.py`: secrets, size, paths, ruff, pytest).
   Aborts immediately if ANY check fails.
2. Stages changes (`git add -A`) and commits with a clear message.
3. Pulls latest remote updates (`git pull --rebase`) if remote branch exists.
4. Pushes cleanly to GitHub (`git push -u origin <current-branch>`).

Usage:
    python scripts/sync_github.py -m "feat(eval): update scorer"
    python scripts/sync_github.py          # Uses automatic timestamped commit message
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], *, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(ROOT),
        check=check,
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _current_branch() -> str:
    proc = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture=True)
    return proc.stdout.strip()


def _has_remote(name: str = "origin") -> bool:
    proc = _run(["git", "remote"], check=False, capture=True)
    return name in proc.stdout.split()


def _remote_branch_exists(branch: str, remote: str = "origin") -> bool:
    proc = _run(["git", "ls-remote", "--heads", remote, branch], check=False, capture=True)
    return bool(proc.stdout.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe one-click GitHub sync (check -> commit -> pull --rebase -> push).")
    parser.add_argument("-m", "--message", type=str, default="", help="Commit message (optional).")
    parser.add_argument("--dry-run", action="store_true", help="Run checks and show status without committing or pushing.")
    args = parser.parse_args()

    print("=== Step 1/4: 运行推送前安全与单测体检 (check_repo.py) ===")
    check_proc = _run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / "check_repo.py")], check=False)
    if check_proc.returncode != 0:
        print("\n[BLOCKED] 体检未通过，已自动阻止上传！请按上方提示修复后重试。")
        return 1

    if not (ROOT / ".git").exists():
        print("\n[ERROR] 当前目录尚未初始化 Git 仓库。请先运行 `git init -b main` 并绑定 GitHub 远程仓库。")
        return 1

    branch = _current_branch()
    status_proc = _run(["git", "status", "--porcelain"], capture=True)
    has_changes = bool(status_proc.stdout.strip())

    print(f"\n=== Step 2/4: 检查本地改动 (当前分支: {branch}) ===")
    if has_changes:
        print(status_proc.stdout.strip())
    else:
        print("工作区没有新的未提交改动。")

    if args.dry_run:
        print("\n[DRY-RUN] 仅预检，未执行 commit 或 push。")
        return 0

    if has_changes:
        commit_msg = args.message.strip() or f"chore: sync updates ({datetime.now().strftime('%Y-%m-%d %H:%M')})"
        print(f"\n=== Step 3/4: 暂存并提交 ({commit_msg}) ===")
        _run(["git", "add", "-A"])
        _run(["git", "commit", "-m", commit_msg])
    else:
        print("\n=== Step 3/4: 跳过 commit，检查是否需要推送已有提交 ===")

    if not _has_remote("origin"):
        print("\n[WARN] 尚未绑定远程仓库 `origin`，已完成本地提交但无法推送到 GitHub。")
        return 0

    print(f"\n=== Step 4/4: 同步云端 GitHub (origin/{branch}) ===")
    if _remote_branch_exists(branch, "origin"):
        pull_proc = _run(["git", "pull", "--rebase", "origin", branch], check=False)
        if pull_proc.returncode != 0:
            print("\n[ERROR] 拉取云端更新时发生冲突，请先解决冲突后再重试。")
            return 1

    push_proc = _run(["git", "push", "-u", "origin", branch], check=False)
    if push_proc.returncode != 0:
        print("\n[ERROR] 推送失败，请检查网络连接或 GitHub 登录状态（`gh auth status`）。")
        return 1

    print(f"\n[DONE] 云端 GitHub 仓库 (origin/{branch}) 已成功同步更新！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
