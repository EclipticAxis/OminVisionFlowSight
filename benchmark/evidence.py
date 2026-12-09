r"""共享证据采集工具（stdlib-only）：git 状态与模型文件 provenance。

从 ``benchmark/benchmark_visioncore_cutover.py`` 迁出，供 benchmark 主脚本与
真实摄像头 E2E 支持设施（``tests/_visioncore_e2e_support.py``）复用，保证
两类证据 artifact 的 provenance 口径完全一致：

- ``git_info``：git 命令失败时 revision/short/branch 回退 "unknown"、
  dirty 回退 None（JSON null）——"无法判断"不得与"确定干净"（False）混淆；
- ``model_file_provenance``：SHA-256 按 1 MiB 块流式读取，内存占用与模型
  大小无关；``path`` 原样保留调用方传入写法（相对/绝对均可，入库/公开
  artifact 推荐相对路径）。

本模块只允许依赖标准库：CI 轻量守护（tests/test_visioncore_e2e_evidence.py）
会在无 numpy / PyQt / torch 的环境下导入它。
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def git_info(repo: Path = ROOT) -> dict:
    """采集 git revision / 分支 / 脏标记。

    git 命令失败时 revision/short/branch 回退 "unknown"；dirty 回退
    None（JSON null）——"无法判断"不得与"确定干净"（False）混淆。
    """
    def _git(*args: str) -> str | None:
        """成功返回 stripped stdout（可能为空串），任何失败返回 None。"""
        try:
            out = subprocess.run(
                ["git", *args], cwd=str(repo), capture_output=True, text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if out.returncode != 0:
            return None
        return out.stdout.strip()

    revision = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    untracked = _git("ls-files", "--others", "--exclude-standard")
    return {
        "revision": revision or "unknown",
        "short": (revision[:8] if revision else "unknown"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        "dirty": (len(status) > 0) if status is not None else None,
        "untracked_count": (
            len([line for line in untracked.splitlines() if line.strip()])
            if untracked is not None else None
        ),
    }


def model_file_provenance(model_path: str | None) -> dict | None:
    """流式计算模型文件自身 provenance：path / size_bytes / sha256。

    仅在显式提供模型路径时记录；``None`` 入参（orchestration/桩化模式）
    返回 None。``path`` 原样保留用户传入写法（绝对路径也会记录，入库/
    公开 artifact 推荐相对路径）；SHA-256 按 1 MiB 块流式读取，内存占用
    与模型大小无关。报告记录的是模型文件内容身份，不依赖 git clean。
    """
    if model_path is None:
        return None
    digest = hashlib.sha256()
    size = 0
    with open(model_path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return {
        "path": model_path,
        "size_bytes": size,
        "sha256": digest.hexdigest(),
    }
