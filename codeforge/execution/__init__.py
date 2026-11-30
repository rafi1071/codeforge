"""Execution engine: safe patching, <10ms static pruning gate, sandbox, and test verification."""

from codeforge.execution.failure_taxonomy import classify_failure, extract_localized_error
from codeforge.execution.patcher import apply_edits_to_dir, parse_model_edits, validate_rel_path
from codeforge.execution.sandbox import SandboxExecution, SubprocessSandbox
from codeforge.execution.static_gate import StaticPruningGate
from codeforge.execution.test_runner import TestRunner

__all__ = [
    "SandboxExecution",
    "StaticPruningGate",
    "SubprocessSandbox",
    "TestRunner",
    "apply_edits_to_dir",
    "classify_failure",
    "extract_localized_error",
    "parse_model_edits",
    "validate_rel_path",
]
