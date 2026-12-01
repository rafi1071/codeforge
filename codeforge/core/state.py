"""Lightweight shared state objects for CODEFORGE orchestration and verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FailureCategory(str, Enum):
    """Eight-class execution failure taxonomy from the CODEFORGE research design."""

    NONE = "none"
    SYNTAX = "syntax"
    TYPE = "type"
    LOGIC = "logic"
    INTEGRATION = "integration"
    DEPENDENCY = "dependency"
    REGRESSION = "regression"
    SECURITY = "security"
    TEST_QUALITY = "test_quality"


class StrategyTier(str, Enum):
    """Compute tiers ordered from zero-token tools to deep reasoning."""

    DETERMINISTIC_TOOL = "deterministic_tool"
    SMALL_MODEL = "small_model"
    MEDIUM_MODEL = "medium_model"
    STRONG_MODEL = "strong_model"


class EditStrategy(str, Enum):
    """Engineering solution strategies learned via execution and regression feedback."""

    SURGICAL_SINGLE_FN = "surgical_single_fn"
    DEPENDENCY_PATCH = "dependency_patch"
    EXPAND_CONTEXT_FIRST = "expand_context_first"
    BROAD_REWRITE = "broad_rewrite"


@dataclass
class TaskSpec:
    """Normalized representation of an engineering request."""

    task_id: str
    description: str
    target_files: list[str] = field(default_factory=list)
    test_command: list[str] = field(default_factory=list)
    acceptance_criteria: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedTask:
    """Output of the Task Understanding Engine."""

    spec: TaskSpec
    intent: str  # "rename_symbol", "fix_bug", "implement_feature", "refactor", "optimize", "security"
    keywords: list[str]
    symbol_hints: list[str]
    is_deterministic_eligible: bool
    deterministic_action: dict[str, Any] | None = None
    estimated_uncertainty: float = 0.5
    estimated_risk: float = 0.5


@dataclass
class FileEdit:
    """Single file mutation produced by a tool or model."""

    path: str
    new_content: str
    rationale: str = ""


@dataclass
class StaticGateResult:
    """Sub-10ms deterministic verification gate before execution."""

    passed: bool
    elapsed_ms: float
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ExecutionOutcome:
    """Verified result of running tests inside an isolated sandbox."""

    passed: bool
    tests_run: int
    tests_passed: int
    tests_failed: int
    regression_count: int
    exit_code: int
    wall_time_sec: float
    cpu_time_sec: float
    peak_rss_mb: float
    failure_category: FailureCategory = FailureCategory.NONE
    localized_error: str = ""
    stdout: str = ""
    stderr: str = ""

    @property
    def pass_ratio(self) -> float:
        """Fraction of tests passed in [0.0, 1.0]."""
        if self.tests_run <= 0:
            return 1.0 if self.passed else 0.0
        return self.tests_passed / self.tests_run

    @property
    def surprise(self) -> float:
        """Active-inference surprise signal in [0.0, 1.0] (0 = fully expected/passing)."""
        if self.passed and self.regression_count == 0:
            return 0.0
        base = 1.0 - self.pass_ratio
        reg_penalty = min(0.3, 0.1 * self.regression_count)
        return min(1.0, max(0.05, base + reg_penalty))


@dataclass
class PatchCandidate:
    """Candidate solution branch explored during bounded-rational search."""

    candidate_id: str
    tier: StrategyTier
    edits: list[FileEdit]
    reasoning_trace: str
    input_tokens: int = 0
    output_tokens: int = 0
    model_cost_usd: float = 0.0
    static_gate: StaticGateResult | None = None
    execution: ExecutionOutcome | None = None
    parent_id: str | None = None
    iteration: int = 0
    solution_strategy: str = EditStrategy.SURGICAL_SINGLE_FN.value

    @property
    def score(self) -> tuple[int, int, float, int, int]:
        """Higher is better: (verified_pass, static_pass, pass_ratio, -regressions, -changed_chars)."""
        verified = 1 if (self.execution and self.execution.passed) else 0
        static_ok = 1 if (self.static_gate and self.static_gate.passed) else 0
        ratio = self.execution.pass_ratio if self.execution else 0.0
        regressions = self.execution.regression_count if self.execution else 999
        edit_size = sum(len(e.new_content) for e in self.edits)
        return (verified, static_ok, ratio, -regressions, -edit_size)


@dataclass
class TaskResult:
    """Final task outcome plus exact resource and cost accounting."""

    task_id: str
    success: bool
    strategy_used: StrategyTier
    escalations: int
    iterations: int
    model_calls: int
    input_tokens: int
    output_tokens: int
    context_files_inspected: int
    wall_time_sec: float
    cpu_time_sec: float
    peak_rss_mb: float
    total_cost_usd: float
    applied_edits: list[FileEdit] = field(default_factory=list)
    best_candidate: PatchCandidate | None = None
    failure_category: FailureCategory = FailureCategory.NONE
    error_summary: str = ""
    retrieved_memories: list[str] = field(default_factory=list)
    adversarial_probes_passed: int = 0
    adversarial_probes_total: int = 0
    solution_strategy: str = EditStrategy.SURGICAL_SINGLE_FN.value
    plan_summary: str = ""
