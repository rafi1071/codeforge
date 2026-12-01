"""High-level CODEFORGE Coding Engine Python SDK for IDE, CI, and agent integrations."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from codeforge.config import CodeforgeConfig, HardwareProfile
from codeforge.core.orchestrator import Orchestrator
from codeforge.core.state import TaskSpec
from codeforge.models.adapters import TieredModelRegistry


class CodeforgeEngine:
    """Headless coding intelligence engine exposing index, retrieve, solve, and metrics."""

    def __init__(
        self,
        workspace_root: Path | str,
        config: CodeforgeConfig | None = None,
        registry: TieredModelRegistry | None = None,
    ) -> None:
        root = Path(workspace_root).resolve()
        self.config = config or CodeforgeConfig(workspace_root=root)
        self.orchestrator = Orchestrator(self.config, registry=registry)

    def close(self) -> None:
        """Close underlying SQLite stores cleanly."""
        self.orchestrator.close()

    def __enter__(self) -> CodeforgeEngine:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def index(self) -> dict[str, Any]:
        """Incrementally index workspace files, AST symbols, and dependency edges."""
        stats = self.orchestrator.store.index_workspace(self.orchestrator.workspace_root)
        return asdict(stats)

    def retrieve(
        self,
        query: str,
        target_files: list[str] | None = None,
        strategy: str | None = None,
        token_budget: int | None = None,
    ) -> dict[str, Any]:
        """Retrieve relevant codebase slices using the persistent structural graph."""
        self.orchestrator.store.index_workspace(self.orchestrator.workspace_root)
        parsed = self.orchestrator.task_parser.parse(
            TaskSpec(task_id="sdk-retrieve", description=query, target_files=target_files or [])
        )
        res = self.orchestrator.retriever.retrieve(
            parsed,
            strategy=strategy or self.config.context_strategy,
            token_budget=token_budget or self.config.max_context_tokens,
        )
        return {
            "strategy": res.strategy,
            "total_tokens": res.total_tokens,
            "files_inspected": res.files_inspected,
            "dependency_depth": res.dependency_depth,
            "elapsed_ms": res.elapsed_ms,
            "slices": [asdict(s) for s in res.slices],
        }

    def solve(
        self,
        description: str,
        task_id: str = "sdk-solve",
        target_files: list[str] | None = None,
        test_command: list[str] | None = None,
        apply_to_workspace: bool = False,
    ) -> dict[str, Any]:
        """Solve, verify, and optionally apply an engineering task inside an isolated sandbox."""
        spec = TaskSpec(
            task_id=task_id,
            description=description,
            target_files=target_files or [],
            test_command=test_command or [],
        )
        res = self.orchestrator.solve(spec, apply_to_workspace=apply_to_workspace)
        return {
            "task_id": res.task_id,
            "success": res.success,
            "strategy_used": res.strategy_used.value,
            "escalations": res.escalations,
            "iterations": res.iterations,
            "model_calls": res.model_calls,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "context_files_inspected": res.context_files_inspected,
            "wall_time_sec": res.wall_time_sec,
            "cpu_time_sec": res.cpu_time_sec,
            "total_cost_usd": res.total_cost_usd,
            "failure_category": res.failure_category.value,
            "error_summary": res.error_summary,
            "edits": [asdict(e) for e in res.applied_edits],
        }

    def metrics(self) -> dict[str, Any]:
        """Return repository graph, verified experience memory, and hardware profile telemetry."""
        return {
            "hardware": asdict(HardwareProfile.detect()),
            "graph": self.orchestrator.store.summary_stats(),
            "memory": self.orchestrator.memory.stats(),
            "routing_policy": self.orchestrator.router.policy,
        }
