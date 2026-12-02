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
from codeforge.evaluation.ablation import ablation_profiles, build_ablation_payload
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
    setup_commands: list[list[str]] = field(default_factory=list)
    verification_commit: str = ""
    verification_paths: list[str] = field(default_factory=list)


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
        raw_setup = obj.get("setup_commands") or []
        setup_cmds = [c.split() if isinstance(c, str) else list(c) for c in raw_setup]
        instances.append(
            OSSTaskInstance(
                instance_id=str(obj["instance_id"]),
                repo=str(obj["repo"]),
                base_commit=str(obj.get("base_commit", "HEAD")),
                problem_statement=str(obj["problem_statement"]),
                test_command=list(cmd),
                target_files=list(obj.get("target_files") or []),
                setup_commands=setup_cmds,
                verification_commit=str(obj.get("verification_commit", "")),
                verification_paths=list(obj.get("verification_paths") or []),
            )
        )
    return instances


def _ensure_repo_mirror(repo: str, cache_dir: Path, mirror_cache: dict[str, Path]) -> str:
    if repo not in mirror_cache:
        dst = cache_dir / f"mirror_{len(mirror_cache)}"
        subprocess.run(["git", "clone", "--quiet", repo, str(dst)], check=True)
        mirror_cache[repo] = dst
    return str(mirror_cache[repo])


def _extract_verification_files(repo_dir: Path, inst: OSSTaskInstance) -> dict[str, str]:
    if not inst.verification_commit or not inst.verification_paths:
        return {}
    out: dict[str, str] = {}
    for rel_path in inst.verification_paths:
        norm = rel_path.replace("\\", "/")
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "show", f"{inst.verification_commit}:{norm}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        out[norm] = proc.stdout
    return out


def _build_oss_spec(inst: OSSTaskInstance, repo_dir: Path) -> TaskSpec:
    vfiles = _extract_verification_files(repo_dir, inst)
    meta = {"verification_files": vfiles} if vfiles else {}
    return TaskSpec(
        task_id=inst.instance_id,
        description=inst.problem_statement,
        target_files=inst.target_files,
        test_command=inst.test_command,
        metadata=meta,
    )


def evaluate_oss_tasks(
    instances: list[OSSTaskInstance],
    registry: TieredModelRegistry,
    routing_policy: str = "rule",
    prefer_docker_sandbox: bool = False,
) -> tuple[BenchmarkSummary, list[TaskResult]]:
    """Clone/checkout each task repo into an isolated temp dir and evaluate CODEFORGE."""
    results: list[TaskResult] = []
    mirror_cache: dict[str, Path] = {}
    with tempfile.TemporaryDirectory(prefix="codeforge_oss_") as tmp:
        tmp_path = Path(tmp)
        mirror_root = tmp_path / "mirrors"
        mirror_root.mkdir()
        for idx, inst in enumerate(instances):
            src = _ensure_repo_mirror(inst.repo, mirror_root, mirror_cache)
            repo_dir = tmp_path / f"repo_{idx}"
            _prepare_repo(src, inst.base_commit, repo_dir, inst.setup_commands)
            cfg = CodeforgeConfig(
                workspace_root=repo_dir,
                state_dir=tmp_path / f"state_{idx}",
                routing_policy=routing_policy,
                prefer_docker_sandbox=prefer_docker_sandbox,
                max_context_tokens=2400,
                enable_adversarial_tests=False,
            )
            spec = _build_oss_spec(inst, repo_dir)
            with Orchestrator(cfg, registry=registry) as orch:
                results.append(orch.solve(spec, apply_to_workspace=False))
    return summarize_task_results(f"oss_{routing_policy}", results), results


def run_oss_ablation(
    instances: list[OSSTaskInstance],
    registry: TieredModelRegistry,
    output_dir: Path | None = None,
    prefer_docker_sandbox: bool = False,
    profiles: tuple[str, ...] | None = None,
) -> dict[str, object]:
    """Run controlled 4-way ablation across real external git/SWE-bench JSONL tasks."""
    results_by_profile: dict[str, list[TaskResult]] = {}
    collected_trajs: list[Path] = []
    mirror_cache: dict[str, Path] = {}

    with tempfile.TemporaryDirectory(prefix="codeforge_oss_abl_") as tmp:
        tmp_path = Path(tmp)
        mirror_root = tmp_path / "mirrors"
        mirror_root.mkdir()
        selected = set(profiles) if profiles else None
        for label, cfg_tpl in ablation_profiles(tmp_path, tmp_path / "state"):
            if selected and label not in selected:
                continue
            results_by_profile[label] = []
            for idx, inst in enumerate(instances):
                src = _ensure_repo_mirror(inst.repo, mirror_root, mirror_cache)
                task_tmp = tmp_path / f"{label}_{idx}"
                repo_dir = task_tmp / "repo"
                state_dir = task_tmp / "state"
                _prepare_repo(src, inst.base_commit, repo_dir, inst.setup_commands)
                cfg = CodeforgeConfig(
                    workspace_root=repo_dir,
                    state_dir=state_dir,
                    context_strategy=cfg_tpl.context_strategy,
                    routing_policy=cfg_tpl.routing_policy,
                    max_context_tokens=max(2400, cfg_tpl.max_context_tokens),
                    max_repair_iterations=cfg_tpl.max_repair_iterations,
                    beam_width=cfg_tpl.beam_width,
                    enable_static_gate=cfg_tpl.enable_static_gate,
                    allow_escalation=cfg_tpl.allow_escalation,
                    prefer_docker_sandbox=prefer_docker_sandbox,
                    enable_adversarial_tests=False,
                    enable_memory=cfg_tpl.enable_memory,
                    log_trajectories=cfg_tpl.log_trajectories,
                )
                spec = _build_oss_spec(inst, repo_dir)
                with Orchestrator(cfg, registry=registry) as orch:
                    res = orch.solve(spec, apply_to_workspace=False)
                results_by_profile[label].append(res)
                print(
                    f"[oss/{label}] {inst.instance_id}: ok={res.success} "
                    f"tier={res.strategy_used.value} calls={res.model_calls} ({res.wall_time_sec}s)",
                    flush=True,
                )
                traj_file = state_dir / "trajectories.jsonl"
                if traj_file.exists():
                    collected_trajs.append(traj_file)

        return build_ablation_payload(
            suite="oss_jsonl",
            mode="live-oss-execution",
            tasks_count=len(instances),
            results_by_profile=results_by_profile,
            collected_trajs=collected_trajs,
            output_dir=output_dir,
            file_stem="oss_ablation",
        )


def _prepare_repo(
    repo: str,
    base_commit: str,
    dst: Path,
    setup_commands: list[list[str]] | None = None,
) -> None:
    subprocess.run(["git", "clone", "--quiet", repo, str(dst)], check=True)
    if base_commit and base_commit != "HEAD":
        subprocess.run(["git", "-C", str(dst), "checkout", "--quiet", base_commit], check=True)
    for cmd in setup_commands or []:
        subprocess.run(cmd, cwd=str(dst), check=True)
