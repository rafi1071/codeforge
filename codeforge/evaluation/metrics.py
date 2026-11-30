"""Experimental cost equation C_task and aggregate evaluation telemetry."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from codeforge.core.state import FailureCategory, TaskResult


@dataclass(frozen=True)
class BenchmarkSummary:
    """Measured aggregate metrics across a reproducible evaluation suite."""

    label: str
    tasks_total: int
    tasks_passed: int
    success_rate: float
    total_cost_usd: float
    cost_per_successful_task: float | None
    median_wall_time_sec: float
    mean_model_calls: float
    mean_input_tokens: float
    mean_output_tokens: float
    mean_context_files: float
    regression_rate: float


def summarize_task_results(label: str, results: list[TaskResult]) -> BenchmarkSummary:
    """Compute CODEFORGE cost equation C_task and verification telemetry over results."""
    n = len(results)
    if n == 0:
        return BenchmarkSummary(
            label=label,
            tasks_total=0,
            tasks_passed=0,
            success_rate=0.0,
            total_cost_usd=0.0,
            cost_per_successful_task=None,
            median_wall_time_sec=0.0,
            mean_model_calls=0.0,
            mean_input_tokens=0.0,
            mean_output_tokens=0.0,
            mean_context_files=0.0,
            regression_rate=0.0,
        )

    passed = sum(1 for r in results if r.success)
    total_cost = round(sum(r.total_cost_usd for r in results), 8)
    c_task = round(total_cost / passed, 8) if passed > 0 else None
    regressions = sum(
        1
        for r in results
        if r.failure_category == FailureCategory.REGRESSION
        or (r.best_candidate and r.best_candidate.execution and r.best_candidate.execution.regression_count > 0)
    )

    return BenchmarkSummary(
        label=label,
        tasks_total=n,
        tasks_passed=passed,
        success_rate=round(passed / n, 4),
        total_cost_usd=total_cost,
        cost_per_successful_task=c_task,
        median_wall_time_sec=round(statistics.median(r.wall_time_sec for r in results), 4),
        mean_model_calls=round(sum(r.model_calls for r in results) / n, 2),
        mean_input_tokens=round(sum(r.input_tokens for r in results) / n, 1),
        mean_output_tokens=round(sum(r.output_tokens for r in results) / n, 1),
        mean_context_files=round(sum(r.context_files_inspected for r in results) / n, 2),
        regression_rate=round(regressions / n, 4),
    )
