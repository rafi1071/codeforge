"""Four-way thesis ablation comparing Raw Strong, Raw Small, CODEFORGE Small, and CODEFORGE Hybrid."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from codeforge.config import CodeforgeConfig
from codeforge.core.orchestrator import Orchestrator
from codeforge.evaluation.benchmark_suite import (
    BenchmarkTask,
    CEEMiniBenchmark,
    build_calibrated_simulation_registry,
)
from codeforge.evaluation.cee_pro import CEEProBenchmark
from codeforge.evaluation.metrics import BenchmarkSummary, summarize_task_results
from codeforge.models.adapters import TieredModelRegistry


def ablation_profiles(
    repo_dir: Path, state_dir: Path
) -> list[tuple[str, CodeforgeConfig]]:
    """Define the exact 4 controlled configurations to test the CODEFORGE thesis."""
    return [
        (
            "raw_strong_single_pass",
            CodeforgeConfig(
                workspace_root=repo_dir,
                state_dir=state_dir / "raw_strong",
                context_strategy="sequential",
                routing_policy="always_strong",
                max_context_tokens=1600,
                max_repair_iterations=1,
                beam_width=1,
                enable_static_gate=False,
                allow_escalation=False,
                enable_adversarial_tests=False,
                enable_memory=False,
                log_trajectories=False,
            ),
        ),
        (
            "raw_small_single_pass",
            CodeforgeConfig(
                workspace_root=repo_dir,
                state_dir=state_dir / "raw_small",
                context_strategy="sequential",
                routing_policy="always_small",
                max_context_tokens=1600,
                max_repair_iterations=1,
                beam_width=1,
                enable_static_gate=False,
                allow_escalation=False,
                enable_adversarial_tests=False,
                enable_memory=False,
                log_trajectories=False,
            ),
        ),
        (
            "codeforge_small_engine",
            CodeforgeConfig(
                workspace_root=repo_dir,
                state_dir=state_dir / "cf_small",
                context_strategy="structural_graph",
                routing_policy="small_with_tools",
                max_context_tokens=1600,
                max_repair_iterations=3,
                beam_width=2,
                enable_static_gate=True,
                allow_escalation=False,
                enable_adversarial_tests=False,
                enable_memory=True,
                log_trajectories=True,
            ),
        ),
        (
            "codeforge_hybrid_router",
            CodeforgeConfig(
                workspace_root=repo_dir,
                state_dir=state_dir / "cf_hybrid",
                context_strategy="structural_graph",
                routing_policy="rule",
                max_context_tokens=1600,
                max_repair_iterations=3,
                beam_width=2,
                enable_static_gate=True,
                allow_escalation=True,
                enable_adversarial_tests=False,
                enable_memory=True,
                log_trajectories=True,
            ),
        ),
    ]


def format_task_progress_line(prefix: str, task_id: str, res: object) -> str:
    """Render concise live evaluation progress line, surfacing API/model errors or unparsed output."""
    err_note = ""
    if not res.success and res.model_calls == 0 and getattr(res, "error_summary", ""):
        err_clean = str(res.error_summary).replace("\n", " ")[:220]
        err_note = f" err={err_clean}"
    elif not res.success:
        best = getattr(res, "best_candidate", None)
        trace = getattr(best, "reasoning_trace", "") if best else ""
        if best and not getattr(best, "edits", None) and trace:
            err_note = f" note={trace.replace(chr(10), ' ')[:200]}"
    return (
        f"[{prefix}] {task_id}: ok={res.success} "
        f"tier={res.strategy_used.value} calls={res.model_calls} ({res.wall_time_sec}s){err_note}"
    )


def run_four_way_ablation(
    suite: str = "cee_20",
    registry: TieredModelRegistry | None = None,
    output_dir: Path | None = None,
    task_limit: int | None = None,
) -> dict[str, object]:
    """Run controlled 4-way ablation across CEE-Mini (10), CEE-Pro (10), or CEE-20 (20)."""
    suites: list[tuple[str, object, list[BenchmarkTask]]] = []
    if suite in ("cee_mini", "cee_20"):
        b_mini = CEEMiniBenchmark()
        suites.append(("mini", b_mini, b_mini.tasks()))
    if suite in ("cee_pro", "cee_20"):
        b_pro = CEEProBenchmark()
        suites.append(("pro", b_pro, b_pro.tasks()))
    if not suites:
        raise ValueError(f"Unknown benchmark suite: {suite!r}")

    all_tasks = [t for _, _, tlist in suites for t in tlist]
    if task_limit:
        all_tasks = all_tasks[:task_limit]
    allowed_ids = {t.spec.task_id for t in all_tasks}

    mode = "live-model-execution" if registry is not None else "calibrated-simulation-with-real-execution"
    active_registry = registry or build_calibrated_simulation_registry(all_tasks)

    results_by_profile: dict[str, list] = {}
    collected_trajs: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="codeforge_ablation_") as tmp:
        tmp_path = Path(tmp)
        for label, cfg_template in ablation_profiles(tmp_path, tmp_path / "state"):
            results_by_profile[label] = []
            for sub_name, bench_obj, sub_tasks in suites:
                filtered = [t for t in sub_tasks if t.spec.task_id in allowed_ids]
                if not filtered:
                    continue
                repo_dir = tmp_path / f"{label}_{sub_name}_repo"
                bench_obj.create_workspace(repo_dir)
                state_sub = tmp_path / f"{label}_{sub_name}_state"
                cfg = CodeforgeConfig(
                    workspace_root=repo_dir,
                    state_dir=state_sub,
                    context_strategy=cfg_template.context_strategy,
                    routing_policy=cfg_template.routing_policy,
                    max_context_tokens=cfg_template.max_context_tokens,
                    max_repair_iterations=cfg_template.max_repair_iterations,
                    beam_width=cfg_template.beam_width,
                    enable_static_gate=cfg_template.enable_static_gate,
                    allow_escalation=cfg_template.allow_escalation,
                    enable_adversarial_tests=cfg_template.enable_adversarial_tests,
                    enable_memory=cfg_template.enable_memory,
                    log_trajectories=cfg_template.log_trajectories,
                )
                with Orchestrator(cfg, registry=active_registry) as orch:
                    for bt in filtered:
                        r = orch.solve(bt.spec, apply_to_workspace=False)
                        results_by_profile[label].append(r)
                        if registry is not None:
                            print(format_task_progress_line(label, bt.spec.task_id, r), flush=True)
                traj_file = state_sub / "trajectories.jsonl"
                if traj_file.exists():
                    collected_trajs.append(traj_file)

        return build_ablation_payload(
            suite=suite,
            mode=mode,
            tasks_count=len(all_tasks),
            results_by_profile=results_by_profile,
            collected_trajs=collected_trajs,
            output_dir=output_dir,
            file_stem="four_way_ablation",
        )


def build_ablation_payload(
    suite: str,
    mode: str,
    tasks_count: int,
    results_by_profile: dict[str, list],
    collected_trajs: list[Path],
    output_dir: Path | None = None,
    file_stem: str = "four_way_ablation",
) -> dict[str, object]:
    """Aggregate 4-way ablation summaries, merge trajectories, and write JSON/Markdown reports."""
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        merged_traj = output_dir / "trajectories.jsonl"
        with merged_traj.open("w", encoding="utf-8") as dst:
            for src_traj in collected_trajs:
                if src_traj.exists():
                    with src_traj.open("r", encoding="utf-8") as src:
                        shutil.copyfileobj(src, dst)

    summaries: list[BenchmarkSummary] = [
        summarize_task_results(label, res_list) for label, res_list in results_by_profile.items()
    ]
    by_label = {s.label: s for s in summaries}
    strong_c = by_label["raw_strong_single_pass"].cost_per_successful_task if "raw_strong_single_pass" in by_label else None
    hybrid_c = by_label["codeforge_hybrid_router"].cost_per_successful_task if "codeforge_hybrid_router" in by_label else None
    cost_reduction_pct = (
        round((1.0 - (hybrid_c / strong_c)) * 100.0, 1)
        if strong_c and hybrid_c is not None
        else None
    )
    small_uplift_pp = (
        round(
            (by_label["codeforge_small_engine"].success_rate - by_label["raw_small_single_pass"].success_rate) * 100.0,
            1,
        )
        if "codeforge_small_engine" in by_label and "raw_small_single_pass" in by_label
        else None
    )

    first_error = next(
        (
            r.error_summary
            for res_list in results_by_profile.values()
            for r in res_list
            if not r.success and r.model_calls == 0 and getattr(r, "error_summary", "")
        ),
        "",
    )
    payload: dict[str, object] = {
        "suite": suite,
        "mode": mode,
        "tasks_count": tasks_count,
        "small_model_uplift_percentage_points": small_uplift_pp,
        "hybrid_cost_reduction_vs_raw_strong_pct": cost_reduction_pct,
        "first_error": first_error or None,
        "summaries": [asdict(s) for s in summaries],
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{file_stem}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (output_dir / f"{file_stem}.md").write_text(_format_ablation_md(payload), encoding="utf-8")

    return payload


def _format_ablation_md(payload: dict[str, object]) -> str:
    lines = [
        f"# CODEFORGE 4-Way Thesis Ablation (`{payload['suite']}`)",
        "",
        f"> Mode: `{payload['mode']}` · Tasks: `{payload['tasks_count']}`",
        f"> Small-model accuracy uplift (`codeforge_small_engine` vs `raw_small_single_pass`): **+{payload['small_model_uplift_percentage_points']} pp**",
        f"> Cost/Success reduction (`codeforge_hybrid_router` vs `raw_strong_single_pass`): **{payload['hybrid_cost_reduction_vs_raw_strong_pct']}%**",
    ]
    if payload.get("first_error"):
        lines.append(f"> **Model Call Error (`calls=0`):** `{payload['first_error']}`")
    lines.extend([
        "",
        "| Configuration | Passed | Success Rate | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Mean Context Files |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in payload["summaries"]:  # type: ignore[index]
        c_task = f"${row['cost_per_successful_task']:.6f}" if row["cost_per_successful_task"] is not None else "N/A"
        lines.append(
            f"| `{row['label']}` | {row['tasks_passed']}/{row['tasks_total']} | "
            f"{row['success_rate']:.0%} | {c_task} | {row['mean_model_calls']} | "
            f"{row['mean_input_tokens']} | {row['mean_context_files']} |"
        )
    return "\n".join(lines) + "\n"
