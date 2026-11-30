"""Eight-category execution failure classifier and traceback localizer."""

from __future__ import annotations

import re

from codeforge.core.state import FailureCategory

_TRACE_FRAME_RE = re.compile(r'File "([^"]+)", line (\d+), in (\S+)')


def classify_failure(
    stdout: str,
    stderr: str,
    exit_code: int,
    regression_count: int = 0,
    tests_run: int = 0,
) -> FailureCategory:
    """Classify an execution failure into the 8-class CODEFORGE failure taxonomy."""
    if exit_code == 0 and regression_count == 0:
        return FailureCategory.NONE

    combined = f"{stdout}\n{stderr}"
    lower = combined.lower()

    if regression_count > 0:
        return FailureCategory.REGRESSION

    if any(tok in combined for tok in ("SyntaxError", "IndentationError", "TabError")):
        return FailureCategory.SYNTAX

    if any(tok in combined for tok in ("ModuleNotFoundError", "ImportError")):
        return FailureCategory.DEPENDENCY

    if any(tok in combined for tok in ("TypeError", "AttributeError")):
        return FailureCategory.TYPE

    if any(tok in lower for tok in ("permissionerror", "unsafe", "sql injection", "traversal", "security")):
        return FailureCategory.SECURITY

    if any(tok in combined for tok in ("ConnectionError", "TimeoutError", "HTTPError", "KeyError", "ContractError")):
        return FailureCategory.INTEGRATION

    if tests_run == 0 and exit_code != 0 and "no tests ran" in lower:
        return FailureCategory.TEST_QUALITY

    if any(tok in combined for tok in ("AssertionError", "FAIL:", "FAILED", "ValueError", "IndexError", "ZeroDivisionError")):
        return FailureCategory.LOGIC

    return FailureCategory.LOGIC


def extract_localized_error(stdout: str, stderr: str, max_lines: int = 12) -> str:
    """Extract compact traceback frames + final assertion/exception lines for repair prompts."""
    combined = "\n".join(part for part in (stderr.strip(), stdout.strip()) if part).splitlines()
    if not combined:
        return ""

    interesting: list[str] = []
    for idx, line in enumerate(combined):
        if _TRACE_FRAME_RE.search(line) or line.startswith(("FAILED", "ERROR", "AssertionError", "E   ")):
            interesting.append(line.strip())
            if idx + 1 < len(combined) and combined[idx + 1].strip():
                interesting.append("  " + combined[idx + 1].strip())
        elif any(
            err in line
            for err in (
                "SyntaxError:",
                "TypeError:",
                "ValueError:",
                "AttributeError:",
                "ImportError:",
                "ModuleNotFoundError:",
                "KeyError:",
                "IndexError:",
                "ZeroDivisionError:",
                "AssertionError:",
            )
        ):
            interesting.append(line.strip())

    if not interesting:
        interesting = [ln.strip() for ln in combined[-max_lines:] if ln.strip()]

    # Deduplicate while preserving order
    deduped = list(dict.fromkeys(interesting))
    return "\n".join(deduped[:max_lines])
