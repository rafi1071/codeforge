"""External open-source repository benchmark loader (SWE-bench / JSONL task schema)."""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from codeforge.config import CodeforgeConfig
from codeforge.core.orchestrator import Orchestrator
from codeforge.core.state import TaskResult, TaskSpec
from codeforge.evaluation.metrics import BenchmarkSummary, summarize_task_results
from codeforge.models.adapters import TieredModelRegistry


@dataclass(frozen=True)
class OSSTaskInstance:
    """Standard external benchmark task record (SWE-bench-compatible JSONL schema)."""

    instance_id: str
    repo: str  # local path or git URL
    base_commit: str
    problem_statement: str
    test_command: list[str]
    target_files: list[str] = field(default_factory=list)


def load_oss_tasks_jsonl(jsonl_path: Path) -> list[OSSTaskInstance]:
    """Load external repository tasks from a JSONL file."""
    instances: list[OSSTaskInstance] = []
    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        cmd = obj.get("test_command") or ["python", "-m", "pytest", "-q"]
        if isinstance(cmd, str):
            cmd = cmd.split()
        instances.append(
            OSSTaskInstance(
                instance_id=str(obj["instance_id"]),
                repo=str(obj["repo"]),
                base_commit=str(obj.get("base_commit", "HEAD")),
                problem_statement=str(obj["problem_statement"]),
                test_command=list(cmd),
                target_files=list(obj.get("target_files") or []),
            )
        )
    return instances


def evaluate_oss_tasks(
    instances: list[OSSTaskInstance],
    registry: TieredModelRegistry,
    routing_policy: str = "rule",
    prefer_docker_sandbox: bool = False,
) -> tuple[BenchmarkSummary, list[TaskResult]]:
    """Clone/checkout each task repo into an isolated temp dir and evaluate CODEFORGE."""
    results: list[TaskResult] = []
    for inst in instances:
        with tempfile.TemporaryDirectory(prefix="codeforge_oss_") as tmp:
            repo_dir = Path(tmp) / "repo"
            _prepare_repo(inst.repo, inst.base_commit, repo_dir)
            cfg = CodeforgeConfig(
                workspace_root=repo_dir,
                state_dir=Path(tmp) / "state",
                routing_policy=routing_policy,
                prefer_docker_sandbox=prefer_docker_sandbox,
                enable_adversarial_tests=False,
            )
            spec = TaskSpec(
                task_id=inst.instance_id,
                description=inst.problem_statement,
                target_files=inst.target_files,
                test_command=inst.test_command,
            )
            with Orchestrator(cfg, registry=registry) as orch:
                results.append(orch.solve(spec, apply_to_workspace=False))
    return summarize_task_results(f"oss_{routing_policy}", results), results


def _prepare_repo(repo: str, base_commit: str, dst: Path) -> None:
    subprocess.run(["git", "clone", "--quiet", repo, str(dst)], check=True)
    if base_commit and base_commit != "HEAD":
        subprocess.run(["git", "-C", str(dst), "checkout", "--quiet", base_commit], check=True)
