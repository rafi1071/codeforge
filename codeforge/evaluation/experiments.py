"""Controlled scientific experiments for CODEFORGE research hypotheses."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from codeforge.config import CodeforgeConfig
from codeforge.core.orchestrator import Orchestrator
from codeforge.core.task_parser import TaskParser
from codeforge.evaluation.ablation import run_four_way_ablation
from codeforge.evaluation.benchmark_suite import (
    CEEMiniBenchmark,
    build_calibrated_simulation_registry,
)
from codeforge.evaluation.cee_pro import CEEProBenchmark
from codeforge.evaluation.metrics import BenchmarkSummary, summarize_task_results
from codeforge.repository.retriever import RepositoryRetriever
from codeforge.repository.store import RepositoryGraphStore


@dataclass(frozen=True)
class RetrievalStrategyMetrics:
    """Empirical metrics for Experiment 1 (Sequential vs Keyword FTS5 vs Structural Graph)."""

    strategy: str
    tasks_evaluated: int
    mean_tokens_supplied: float
    mean_files_inspected: float
    mean_retrieval_ms: float
    target_file_recall: float
    token_reduction_vs_sequential_pct: float


def run_retrieval_experiment(
    token_budget: int = 1200, suite: str = "cee_mini"
) -> list[RetrievalStrategyMetrics]:
    """Experiment 1: Measure real token savings, files inspected, latency, and recall across A/B/C."""
    bench = CEEProBenchmark() if suite == "cee_pro" else CEEMiniBenchmark()
    tasks = bench.tasks()
    parser = TaskParser()

    with tempfile.TemporaryDirectory(prefix="codeforge_exp1_") as tmp:
        repo_dir = Path(tmp) / "repo"
        bench.create_workspace(repo_dir)
        store = RepositoryGraphStore(Path(tmp) / "graph.db")
        store.index_workspace(repo_dir)
        retriever = RepositoryRetriever(repo_dir, store)

        raw_stats: dict[str, list[tuple[int, int, float, float]]] = {}
        for strategy in ("sequential", "keyword", "structural_graph"):
            rows = []
            for bt in tasks:
                parsed = parser.parse(bt.spec)
                res = retriever.retrieve(parsed, strategy=strategy, token_budget=token_budget)
                retrieved_paths = {sl.path for sl in res.slices}
                expected = set(bt.expected_files)
                recall = len(retrieved_paths & expected) / max(1, len(expected))
                rows.append((res.total_tokens, res.files_inspected, res.elapsed_ms, recall))
            raw_stats[strategy] = rows

        store.close()

    seq_mean_tokens = sum(r[0] for r in raw_stats["sequential"]) / len(tasks)
    metrics: list[RetrievalStrategyMetrics] = []
    for strategy in ("sequential", "keyword", "structural_graph"):
        rows = raw_stats[strategy]
        mean_tok = sum(r[0] for r in rows) / len(rows)
        mean_files = sum(r[1] for r in rows) / len(rows)
        mean_ms = sum(r[2] for r in rows) / len(rows)
        mean_rec = sum(r[3] for r in rows) / len(rows)
        reduction = (1.0 - (mean_tok / seq_mean_tokens)) * 100.0 if seq_mean_tokens > 0 else 0.0
        metrics.append(
            RetrievalStrategyMetrics(
                strategy=strategy,
                tasks_evaluated=len(rows),
                mean_tokens_supplied=round(mean_tok, 1),
                mean_files_inspected=round(mean_files, 2),
                mean_retrieval_ms=round(mean_ms, 2),
                target_file_recall=round(mean_rec, 4),
                token_reduction_vs_sequential_pct=round(reduction, 1),
            )
        )
    return metrics


def run_routing_experiment() -> dict[str, object]:
    """Experiment 2: Compare Always-Strong, Always-Small, Rule, and Adaptive Bandit policies.

    Note: Uses calibrated simulation tiers driving real AST static gates, real sandboxed
    subprocess execution, real test suites, and real online router learning.
    """
    bench = CEEMiniBenchmark()
    tasks = bench.tasks()
    registry = build_calibrated_simulation_registry(tasks)
    policies = ("always_strong", "always_small", "rule", "adaptive_bandit")
    summaries: list[BenchmarkSummary] = []

    for policy in policies:
        with tempfile.TemporaryDirectory(prefix=f"codeforge_exp2_{policy}_") as tmp:
            repo_dir = Path(tmp) / "repo"
            state_dir = Path(tmp) / "state"
            bench.create_workspace(repo_dir)

            cfg = CodeforgeConfig(
                workspace_root=repo_dir,
                state_dir=state_dir,
                routing_policy=policy,
                context_strategy="structural_graph",
                max_context_tokens=1400,
                max_repair_iterations=3,
                beam_width=1,
                enable_adversarial_tests=False,
                log_trajectories=True,
            )
            orch = Orchestrator(cfg, registry=registry)
            results = [orch.solve(bt.spec, apply_to_workspace=False) for bt in tasks]
            orch.close()
            summaries.append(summarize_task_results(policy, results))

    return {
        "mode": "calibrated-simulation-with-real-execution",
        "summaries": [asdict(s) for s in summaries],
    }


def save_experiment_report(output_dir: Path) -> Path:
    """Run Exp 1 (CEE-Mini & CEE-Pro), Exp 2 (Routing), and 4-Way Ablation (CEE-20)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    exp1_mini = [asdict(m) for m in run_retrieval_experiment(token_budget=1200, suite="cee_mini")]
    exp1_pro = [asdict(m) for m in run_retrieval_experiment(token_budget=1200, suite="cee_pro")]
    exp2 = run_routing_experiment()
    ablation = run_four_way_ablation(suite="cee_20", output_dir=output_dir)

    payload = {
        "experiment_1_retrieval": exp1_mini,
        "experiment_1_retrieval_pro_43files": exp1_pro,
        "experiment_2_routing": exp2,
        "experiment_3_four_way_ablation_cee20": ablation,
    }
    json_path = output_dir / "baseline_experiments.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# CODEFORGE Baseline Experimental Results",
        "",
        "## Experiment 1A — Repository Retrieval on CEE-Mini (15 files, Real Measurements)",
        "",
        "| Strategy | Mean Tokens | Token Reduction vs Seq | Mean Files Inspected | Target File Recall | Retrieval ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in exp1_mini:
        md_lines.append(
            f"| `{row['strategy']}` | {row['mean_tokens_supplied']} | "
            f"{row['token_reduction_vs_sequential_pct']}% | {row['mean_files_inspected']} | "
            f"{row['target_file_recall']:.2%} | {row['mean_retrieval_ms']} |"
        )

    md_lines.extend(
        [
            "",
            "## Experiment 1B — Repository Retrieval on CEE-Pro (43 files, Real Measurements)",
            "",
            "| Strategy | Mean Tokens | Token Reduction vs Seq | Mean Files Inspected | Target File Recall | Retrieval ms |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in exp1_pro:
        md_lines.append(
            f"| `{row['strategy']}` | {row['mean_tokens_supplied']} | "
            f"{row['token_reduction_vs_sequential_pct']}% | {row['mean_files_inspected']} | "
            f"{row['target_file_recall']:.2%} | {row['mean_retrieval_ms']} |"
        )

    md_lines.extend(
        [
            "",
            "## Experiment 2 — Adaptive Routing vs Fixed Baselines",
            "",
            f"> Mode: `{exp2['mode']}` (real deterministic AST tools, static pruning gate, sandboxed test execution, and online bandit updates; model tiers use calibrated simulation adapters).",
            "",
            "| Policy | Passed | Success Rate | Total Cost ($) | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Median Latency (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in exp2["summaries"]:
        c_task = f"{row['cost_per_successful_task']:.6f}" if row["cost_per_successful_task"] is not None else "N/A"
        md_lines.append(
            f"| `{row['label']}` | {row['tasks_passed']}/{row['tasks_total']} | "
            f"{row['success_rate']:.0%} | {row['total_cost_usd']:.6f} | {c_task} | "
            f"{row['mean_model_calls']} | {row['mean_input_tokens']} | {row['median_wall_time_sec']} |"
        )

    md_lines.extend(
        [
            "",
            "## Experiment 3 — 4-Way Thesis Ablation on CEE-20 (20 Tasks)",
            "",
            f"> Small-model uplift (`codeforge_small_engine` vs `raw_small_single_pass`): **+{ablation['small_model_uplift_percentage_points']} pp**",
            f"> Cost/Success reduction (`codeforge_hybrid_router` vs `raw_strong_single_pass`): **{ablation['hybrid_cost_reduction_vs_raw_strong_pct']}%**",
            "",
            "| Configuration | Passed | Success Rate | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Mean Context Files |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in ablation["summaries"]:  # type: ignore[index]
        c_task = f"{row['cost_per_successful_task']:.6f}" if row["cost_per_successful_task"] is not None else "N/A"
        md_lines.append(
            f"| `{row['label']}` | {row['tasks_passed']}/{row['tasks_total']} | "
            f"{row['success_rate']:.0%} | {c_task} | {row['mean_model_calls']} | "
            f"{row['mean_input_tokens']} | {row['mean_context_files']} |"
        )

    md_path = output_dir / "baseline_experiments.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return md_path
