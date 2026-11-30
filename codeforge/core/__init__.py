"""Core state, task understanding, and orchestration components."""

from codeforge.core.state import (
    ExecutionOutcome,
    FailureCategory,
    FileEdit,
    ParsedTask,
    PatchCandidate,
    StaticGateResult,
    StrategyTier,
    TaskResult,
    TaskSpec,
)
from codeforge.core.task_parser import TaskParser

__all__ = [
    "ExecutionOutcome",
    "FailureCategory",
    "FileEdit",
    "ParsedTask",
    "PatchCandidate",
    "StaticGateResult",
    "StrategyTier",
    "TaskParser",
    "TaskResult",
    "TaskSpec",
]
