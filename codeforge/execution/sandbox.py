"""Isolated ephemeral sandbox execution with scrubbed environment and resource metering."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from codeforge.core.state import FileEdit
from codeforge.execution.patcher import apply_edits_to_dir
from codeforge.repository.scanner import DEFAULT_IGNORE_DIRS


@dataclass(frozen=True)
class SandboxExecution:
    """Raw process execution telemetry from the sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    wall_time_sec: float
    cpu_time_sec: float
    peak_rss_mb: float
    timed_out: bool = False


class SubprocessSandbox:
    """Runs code & tests inside an ephemeral workspace copy with stripped credentials."""

    _SAFE_ENV_KEYS = ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TMP", "TEMP", "LANG", "LC_ALL")

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self.timeout_seconds = timeout_seconds

    def run_with_edits(
        self,
        workspace_root: Path,
        edits: list[FileEdit],
        command: list[str],
        extra_files: dict[str, str] | None = None,
    ) -> SandboxExecution:
        """Copy workspace to an isolated temp dir, apply edits, and execute command."""
        with tempfile.TemporaryDirectory(prefix="codeforge_sbx_") as tmp:
            sbx_root = Path(tmp) / "repo"
            self._copy_repo(workspace_root, sbx_root)
            if edits:
                apply_edits_to_dir(sbx_root, edits)
            if extra_files:
                extra_edits = [FileEdit(path=p, new_content=c) for p, c in extra_files.items()]
                apply_edits_to_dir(sbx_root, extra_edits)
            return self._execute_command(sbx_root, command)

    def _copy_repo(self, src: Path, dst: Path) -> None:
        def _ignore(_cur: str, names: list[str]) -> set[str]:
            return {n for n in names if n in DEFAULT_IGNORE_DIRS or n.endswith(".egg-info")}

        shutil.copytree(src, dst, ignore=_ignore)

    def _scrubbed_env(self, sbx_root: Path) -> dict[str, str]:
        py_path = str(sbx_root)
        src_dir = sbx_root / "src"
        if src_dir.is_dir():
            py_path = f"{py_path}{os.pathsep}{src_dir}"
        env: dict[str, str] = {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": py_path,
            "CODEFORGE_SANDBOX": "1",
        }
        for key in self._SAFE_ENV_KEYS:
            val = os.environ.get(key)
            if val is not None:
                env[key] = val
        return env

    def _execute_command(self, cwd: Path, command: list[str]) -> SandboxExecution:
        resolved_cmd = list(command)
        if resolved_cmd and resolved_cmd[0] == "python":
            resolved_cmd[0] = sys.executable

        env = self._scrubbed_env(cwd)
        t0 = time.perf_counter()
        timed_out = False
        peak_rss_mb = 0.0
        cpu_time_sec = 0.0

        try:
            proc = subprocess.Popen(
                resolved_cmd,
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            peak_rss_mb, cpu_time_sec, stdout, stderr, timed_out = self._wait_and_meter(proc)
            exit_code = -1 if timed_out else (proc.returncode if proc.returncode is not None else -1)
        except OSError as exc:
            stdout = ""
            stderr = str(exc)
            exit_code = -1

        wall_time_sec = round(time.perf_counter() - t0, 4)
        if cpu_time_sec <= 0.0:
            cpu_time_sec = wall_time_sec

        return SandboxExecution(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            wall_time_sec=wall_time_sec,
            cpu_time_sec=round(cpu_time_sec, 4),
            peak_rss_mb=round(peak_rss_mb, 2),
            timed_out=timed_out,
        )

    def _wait_and_meter(self, proc: subprocess.Popen[str]) -> tuple[float, float, str, str, bool]:
        peak_rss = 0.0
        cpu_sec = 0.0
        try:
            import psutil  # type: ignore

            ps_proc = psutil.Process(proc.pid)
        except Exception:
            ps_proc = None

        deadline = time.perf_counter() + self.timeout_seconds
        while proc.poll() is None:
            if ps_proc is not None:
                try:
                    mem_mb = ps_proc.memory_info().rss / (1024 * 1024)
                    peak_rss = max(peak_rss, mem_mb)
                    times = ps_proc.cpu_times()
                    cpu_sec = times.user + times.system
                except Exception:
                    pass
            if time.perf_counter() > deadline:
                proc.kill()
                out, err = proc.communicate()
                return peak_rss, cpu_sec, out, err + "\nTimeoutError: Sandbox execution exceeded limit.", True
            time.sleep(0.02)

        out, err = proc.communicate()
        return peak_rss, cpu_sec, out, err, False
