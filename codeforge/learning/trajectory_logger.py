"""Verified trajectory dataset logger for future SFT and GRPO reinforcement learning."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from codeforge.core.state import PatchCandidate, TaskResult, TaskSpec


class TrajectoryLogger:
    """Logs verified execution trajectories cleanly to JSONL without leaking unverified noise."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        spec: TaskSpec,
        context_strategy: str,
        prompt: str,
        candidates: list[PatchCandidate],
        result: TaskResult,
        test_command: list[str] | None = None,
    ) -> None:
        """Append a structured episode record containing verified winners and failed strategy traces."""
        record = {
            "timestamp": time.time(),
            "task_id": spec.task_id,
            "description": spec.description,
            "target_files": list(spec.target_files),
            "test_command": list(test_command or spec.test_command),
            "success": result.success,
            "strategy_used": result.strategy_used.value,
            "solution_strategy": result.solution_strategy,
            "context_strategy": context_strategy,
            "escalations": result.escalations,
            "iterations": result.iterations,
            "total_cost_usd": result.total_cost_usd,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "prompt": prompt[:6000],
            "verified_edits": [asdict(e) for e in result.applied_edits],
            "candidate_traces": [
                {
                    "candidate_id": c.candidate_id,
                    "tier": c.tier.value,
                    "solution_strategy": c.solution_strategy,
                    "iteration": c.iteration,
                    "reasoning_trace": c.reasoning_trace,
                    "static_passed": c.static_gate.passed if c.static_gate else False,
                    "exec_passed": c.execution.passed if c.execution else False,
                    "pass_ratio": c.execution.pass_ratio if c.execution else 0.0,
                    "regression_count": c.execution.regression_count if c.execution else 0,
                    "failure_category": c.execution.failure_category.value if c.execution else "none",
                    "edits": [asdict(e) for e in c.edits] if c.edits else [],
                }
                for c in candidates
            ],
        }
        with self.output_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
