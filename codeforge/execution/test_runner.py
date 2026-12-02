"""Automated unittest/pytest verification runner with regression and failure classification."""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

from codeforge.core.state import ExecutionOutcome, FileEdit
from codeforge.execution.docker_sandbox import select_sandbox_backend
from codeforge.execution.failure_taxonomy import classify_failure, extract_localized_error

_UNITTEST_RAN_RE = re.compile(r"Ran\s+(\d+)\s+tests?\s+in")
_UNITTEST_FAIL_RE = re.compile(r"failures=(\d+)")
_UNITTEST_ERR_RE = re.compile(r"errors=(\d+)")
_UNITTEST_CASE_FAIL_RE = re.compile(r"^(?:FAIL|ERROR):\s+(\S+\s+\([^)]+\))", re.MULTILINE)
_PYTEST_CASE_FAIL_RE = re.compile(r"^(?:FAILED|ERROR)\s+([^\s(]+::[^\s]+)", re.MULTILINE)
_PYTEST_PASSED_RE = re.compile(r"(\d+)\s+passed")
_PYTEST_FAILED_RE = re.compile(r"(\d+)\s+(?:failed|error|errors)")


class TestRunner:
    """Executes project tests in a sandbox and parses structured verification metrics."""

    def __init__(self, timeout_seconds: float = 15.0, prefer_docker: bool = False) -> None:
        self.sandbox = select_sandbox_backend(prefer_docker=prefer_docker, timeout_seconds=timeout_seconds)
        self.has_pytest = shutil.which("pytest") is not None

    def default_test_command(self, workspace_root: Path) -> list[str]:
        """Choose pytest if installed, otherwise stdlib unittest discovery anchored inside tests/."""
        tests_dir = workspace_root / "tests"
        if self.has_pytest:
            return [sys.executable, "-m", "pytest", "-q"]
        if tests_dir.is_dir():
            return [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "tests", "-v"]
        return [sys.executable, "-m", "unittest", "discover", "-s", ".", "-p", "test_*.py", "-v"]

    @staticmethod
    def _normalize_command(workspace_root: Path, command: list[str]) -> list[str]:
        """Prevent `site-packages/tests/__init__.py` shadowing when running unittest on `tests/*.py`."""
        if (
            len(command) >= 4
            and command[1:3] == ["-m", "unittest"]
            and command[3].startswith("tests/")
            and command[3].endswith(".py")
            and not (workspace_root / "tests" / "__init__.py").exists()
        ):
            fname = Path(command[3]).name
            flags = [arg for arg in command[4:] if arg.startswith("-")]
            return [command[0], "-m", "unittest", "discover", "-s", "tests", "-t", "tests", "-p", fname, *flags]
        return command

    def capture_baseline_failures(
        self,
        workspace_root: Path,
        command: list[str] | None = None,
        extra_files: dict[str, str] | None = None,
    ) -> set[str]:
        """Identify tests already failing before any patch so regressions can be isolated."""
        cmd = self._normalize_command(workspace_root, command or self.default_test_command(workspace_root))
        raw = self.sandbox.run_with_edits(workspace_root, [], cmd, extra_files=extra_files)
        return self._extract_failed_cases(f"{raw.stdout}\n{raw.stderr}")

    @staticmethod
    def _extract_failed_cases(output: str) -> set[str]:
        cases = set(_UNITTEST_CASE_FAIL_RE.findall(output))
        cases |= set(_PYTEST_CASE_FAIL_RE.findall(output))
        return cases

    def verify(
        self,
        workspace_root: Path,
        edits: list[FileEdit],
        command: list[str] | None = None,
        baseline_failures: set[str] | None = None,
        extra_files: dict[str, str] | None = None,
    ) -> ExecutionOutcome:
        """Execute tests against proposed edits and return a scored ExecutionOutcome."""
        cmd = self._normalize_command(workspace_root, command or self.default_test_command(workspace_root))
        raw = self.sandbox.run_with_edits(workspace_root, edits, cmd, extra_files=extra_files)
        tests_run, tests_passed, tests_failed = self._parse_counts(raw.stdout, raw.stderr, raw.exit_code)

        current_failures = self._extract_failed_cases(f"{raw.stdout}\n{raw.stderr}")
        if baseline_failures is not None:
            new_failures = current_failures - baseline_failures
            regression_count = len(new_failures)
        else:
            regression_count = 0

        passed = raw.exit_code == 0 and not raw.timed_out and tests_failed == 0
        category = classify_failure(
            raw.stdout,
            raw.stderr,
            raw.exit_code,
            regression_count=regression_count,
            tests_run=tests_run,
        )
        localized = "" if passed else extract_localized_error(raw.stdout, raw.stderr)

        return ExecutionOutcome(
            passed=passed,
            tests_run=tests_run,
            tests_passed=tests_passed,
            tests_failed=tests_failed,
            regression_count=regression_count,
            exit_code=raw.exit_code,
            wall_time_sec=raw.wall_time_sec,
            cpu_time_sec=raw.cpu_time_sec,
            peak_rss_mb=raw.peak_rss_mb,
            failure_category=category,
            localized_error=localized,
            stdout=raw.stdout,
            stderr=raw.stderr,
        )

    @staticmethod
    def _parse_counts(stdout: str, stderr: str, exit_code: int) -> tuple[int, int, int]:
        combined = f"{stdout}\n{stderr}"
        m_ran = _UNITTEST_RAN_RE.search(combined)
        if m_ran:
            total = int(m_ran.group(1))
            fails = sum(int(x) for x in _UNITTEST_FAIL_RE.findall(combined))
            errs = sum(int(x) for x in _UNITTEST_ERR_RE.findall(combined))
            failed = min(total, fails + errs)
            return total, max(0, total - failed), failed

        passed_m = _PYTEST_PASSED_RE.findall(combined)
        failed_m = _PYTEST_FAILED_RE.findall(combined)
        if passed_m or failed_m:
            passed = sum(int(x) for x in passed_m)
            failed = sum(int(x) for x in failed_m)
            return passed + failed, passed, failed

        return (1, 1, 0) if exit_code == 0 else (1, 0, 1)
