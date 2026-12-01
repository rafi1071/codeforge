"""Docker container sandbox backend with automatic SubprocessSandbox fallback."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from codeforge.core.state import FileEdit
from codeforge.execution.patcher import apply_edits_to_dir
from codeforge.execution.sandbox import SandboxExecution, SubprocessSandbox


class DockerSandbox:
    """Executes patches and tests inside an ephemeral, network-isolated Docker container."""

    def __init__(
        self,
        image: str = "python:3.11-slim",
        timeout_seconds: float = 20.0,
        memory_limit: str = "512m",
        cpu_limit: str = "1.0",
    ) -> None:
        self.image = image
        self.timeout_seconds = timeout_seconds
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit
        self._helper = SubprocessSandbox(timeout_seconds=timeout_seconds)

    @staticmethod
    def is_available() -> bool:
        """Check whether the Docker CLI and daemon are reachable."""
        if shutil.which("docker") is None:
            return False
        try:
            proc = subprocess.run(
                ["docker", "info"],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            return proc.returncode == 0
        except Exception:
            return False

    def build_docker_command(self, host_repo: Path, command: list[str]) -> list[str]:
        """Construct hardened docker run command with disabled network and resource caps."""
        inner_cmd = list(command)
        if inner_cmd and (inner_cmd[0].endswith(("python", "python.exe", "python3")) or "python" in Path(inner_cmd[0]).name.lower()):
            inner_cmd[0] = "python3"
        return [
            "docker",
            "run",
            "--rm",
            "--network=none",
            f"--memory={self.memory_limit}",
            f"--cpus={self.cpu_limit}",
            "--pids-limit=128",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONPATH=/workspace",
            "-e",
            "CODEFORGE_SANDBOX=1",
            "-v",
            f"{host_repo.resolve()}:/workspace:rw",
            "-w",
            "/workspace",
            self.image,
            *inner_cmd,
        ]

    def run_with_edits(
        self,
        workspace_root: Path,
        edits: list[FileEdit],
        command: list[str],
        extra_files: dict[str, str] | None = None,
    ) -> SandboxExecution:
        """Copy workspace to temp dir, apply edits, and run inside an isolated container."""
        with tempfile.TemporaryDirectory(prefix="codeforge_dkr_") as tmp:
            sbx_root = Path(tmp) / "repo"
            self._helper._copy_repo(workspace_root, sbx_root)
            if edits:
                apply_edits_to_dir(sbx_root, edits)
            if extra_files:
                extra_edits = [FileEdit(path=p, new_content=c) for p, c in extra_files.items()]
                apply_edits_to_dir(sbx_root, extra_edits)

            docker_cmd = self.build_docker_command(sbx_root, command)
            t0 = time.perf_counter()
            timed_out = False
            try:
                proc = subprocess.run(
                    docker_cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_seconds,
                )
                exit_code = proc.returncode
                stdout, stderr = proc.stdout, proc.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                exit_code = -1
                stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                stderr = ((exc.stderr or "") if isinstance(exc.stderr, str) else "") + "\nTimeoutError: Docker sandbox exceeded limit."

            wall = round(time.perf_counter() - t0, 4)
            return SandboxExecution(
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                wall_time_sec=wall,
                cpu_time_sec=wall,
                peak_rss_mb=0.0,
                timed_out=timed_out,
            )


def select_sandbox_backend(
    prefer_docker: bool = False, timeout_seconds: float = 15.0
) -> SubprocessSandbox | DockerSandbox:
    """Return DockerSandbox when requested and daemon is ready, else SubprocessSandbox."""
    if prefer_docker and DockerSandbox.is_available():
        return DockerSandbox(timeout_seconds=timeout_seconds)
    return SubprocessSandbox(timeout_seconds=timeout_seconds)
