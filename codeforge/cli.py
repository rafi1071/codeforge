"""Command-line entrypoint for CODEFORGE diagnostics, indexing, solving, and experiments."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from codeforge.config import DEFAULT_TIERS, CodeforgeConfig, HardwareProfile, ModelTierConfig
from codeforge.core.orchestrator import Orchestrator
from codeforge.core.state import StrategyTier, TaskSpec
from codeforge.core.task_parser import TaskParser
from codeforge.evaluation.experiments import run_retrieval_experiment, run_routing_experiment, save_experiment_report
from codeforge.evaluation.live_benchmark import build_live_registry, run_live_routing_benchmark
from codeforge.models.adapters import (
    GeminiAPIAdapter,
    OllamaAdapter,
    OpenAICompatibleAdapter,
    TieredModelRegistry,
    TransformersGPUAdapter,
)
from codeforge.repository.retriever import RepositoryRetriever
from codeforge.repository.store import RepositoryGraphStore


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch CODEFORGE subcommands."""
    parser = argparse.ArgumentParser(prog="codeforge", description="CODEFORGE adaptive coding intelligence")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Inspect host laptop hardware and available local/remote runtimes")

    p_idx = sub.add_parser("index", help="Build or incrementally update SQLite+FTS5 repository graph")
    p_idx.add_argument("path", nargs="?", default=".", help="Repository root path")

    p_ret = sub.add_parser("retrieve", help="Retrieve structural context for a task query")
    p_ret.add_argument("query", help="Task description or symbol query")
    p_ret.add_argument("--path", default=".", help="Repository root path")
    p_ret.add_argument("--strategy", default="structural_graph", choices=["sequential", "keyword", "structural_graph"])
    p_ret.add_argument("--budget", type=int, default=2000, help="Context token budget")

    p_solve = sub.add_parser("solve", help="Solve and verify a coding task inside an isolated sandbox")
    p_solve.add_argument("description", help="Engineering task prompt")
    p_solve.add_argument("--path", default=".", help="Repository root path")
    p_solve.add_argument("--target", action="append", default=[], help="Optional target file")
    p_solve.add_argument("--apply", action="store_true", help="Apply verified patch to workspace")
    p_solve.add_argument(
        "--provider",
        default="deterministic",
        choices=["deterministic", "ollama", "openai_compat", "transformers", "gemini"],
    )
    p_solve.add_argument("--model", default="qwen2.5-coder:1.5b", help="Model ID for live provider")
    p_solve.add_argument("--base-url", default="", help="Base URL for ollama or openai_compat endpoint")

    sub.add_parser("exp-retrieval", help="Run Experiment 1: Sequential vs Keyword vs Structural Graph")
    sub.add_parser("exp-routing", help="Run Experiment 2: Adaptive Routing vs Fixed Baselines (simulation)")

    p_live = sub.add_parser("exp-live", help="Run CEE-Mini with live cloud GPU or API model tiers")
    p_live.add_argument("--provider", required=True, choices=["transformers", "ollama", "openai_compat", "gemini"])
    p_live.add_argument("--small-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct", help="Small tier model ID")
    p_live.add_argument("--medium-model", default="", help="Optional medium tier model ID (defaults to strong-model)")
    p_live.add_argument("--strong-model", default="Qwen/Qwen2.5-Coder-7B-Instruct", help="Strong tier model ID")
    p_live.add_argument("--base-url", default="", help="Base URL for ollama or openai_compat")
    p_live.add_argument("--policies", nargs="+", default=["always_strong", "always_small", "rule", "adaptive_bandit"])
    p_live.add_argument("--limit", type=int, default=0, help="Optional task limit (0 = all 10 CEE-Mini tasks)")
    p_live.add_argument("--out", default="research/results_live", help="Output directory for JSON and trajectories")

    p_rep = sub.add_parser("exp-report", help="Run all baseline experiments and write JSON/Markdown reports")
    p_rep.add_argument("--out", default="research/results", help="Output report directory")

    args = parser.parse_args(argv)

    if args.command == "doctor":
        return _cmd_doctor()
    if args.command == "index":
        return _cmd_index(Path(args.path))
    if args.command == "retrieve":
        return _cmd_retrieve(Path(args.path), args.query, args.strategy, args.budget)
    if args.command == "solve":
        return _cmd_solve(args)
    if args.command == "exp-retrieval":
        print(json.dumps([vars(m) for m in run_retrieval_experiment()], indent=2))
        return 0
    if args.command == "exp-routing":
        print(json.dumps(run_routing_experiment(), indent=2))
        return 0
    if args.command == "exp-live":
        return _cmd_exp_live(args)
    if args.command == "exp-report":
        report_path = save_experiment_report(Path(args.out))
        print(f"Wrote experiment report to {report_path}")
        return 0
    return 1


def _cmd_doctor() -> int:
    hw = HardwareProfile.detect()
    tools = {name: bool(shutil.which(name)) for name in ("git", "ollama", "docker", "pytest", "ruff")}
    report = {
        "hardware": vars(hw),
        "python": sys.version.split()[0],
        "tools": tools,
        "notes": (
            "On <=8GB RAM without a GPU, run deterministic AST tools locally, "
            "tiny <=1.5B-3B Q4 models via Ollama/llama.cpp, or connect an OpenAI-compatible remote endpoint."
        ),
    }
    print(json.dumps(report, indent=2))
    return 0


def _cmd_index(root: Path) -> int:
    root = root.resolve()
    store = RepositoryGraphStore(root / ".codeforge" / "repo_graph.db")
    stats = store.index_workspace(root)
    store.close()
    print(json.dumps(vars(stats), indent=2))
    return 0


def _cmd_retrieve(root: Path, query: str, strategy: str, budget: int) -> int:
    root = root.resolve()
    store = RepositoryGraphStore(root / ".codeforge" / "repo_graph.db")
    store.index_workspace(root)
    parsed = TaskParser().parse(TaskSpec(task_id="cli-retrieve", description=query))
    res = RepositoryRetriever(root, store).retrieve(parsed, strategy=strategy, token_budget=budget)
    store.close()
    print(
        json.dumps(
            {
                "strategy": res.strategy,
                "total_tokens": res.total_tokens,
                "files_inspected": res.files_inspected,
                "dependency_depth": res.dependency_depth,
                "elapsed_ms": res.elapsed_ms,
                "slices": [{"path": s.path, "lines": f"{s.start_line}-{s.end_line}", "tokens": s.tokens, "reason": s.reason} for s in res.slices],
            },
            indent=2,
        )
    )
    return 0


def _cmd_solve(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    cfg = CodeforgeConfig(workspace_root=root)
    adapters = {}
    if args.provider == "ollama":
        t_cfg = ModelTierConfig(
            name="small_model",
            provider="ollama",
            model_id=args.model,
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
            base_url=args.base_url or "http://127.0.0.1:11434",
        )
        adapters[StrategyTier.SMALL_MODEL] = OllamaAdapter(t_cfg)
    elif args.provider == "openai_compat":
        t_cfg = ModelTierConfig(
            name="small_model",
            provider="openai_compat",
            model_id=args.model,
            input_cost_per_1m=DEFAULT_TIERS["small_model"].input_cost_per_1m,
            output_cost_per_1m=DEFAULT_TIERS["small_model"].output_cost_per_1m,
            base_url=args.base_url,
        )
        adapters[StrategyTier.SMALL_MODEL] = OpenAICompatibleAdapter(t_cfg)
    elif args.provider == "transformers":
        t_cfg = ModelTierConfig(
            name="small_model",
            provider="transformers",
            model_id=args.model,
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
        )
        adapters[StrategyTier.SMALL_MODEL] = TransformersGPUAdapter(t_cfg)
    elif args.provider == "gemini":
        t_cfg = ModelTierConfig(
            name="small_model",
            provider="gemini",
            model_id=args.model,
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
            api_key_env="GEMINI_API_KEY",
        )
        adapters[StrategyTier.SMALL_MODEL] = GeminiAPIAdapter(t_cfg)

    orch = Orchestrator(cfg, registry=TieredModelRegistry(adapters))
    try:
        res = orch.solve(
            TaskSpec(task_id="cli-solve", description=args.description, target_files=args.target),
            apply_to_workspace=bool(args.apply),
        )
    finally:
        orch.close()

    print(
        json.dumps(
            {
                "task_id": res.task_id,
                "success": res.success,
                "strategy_used": res.strategy_used.value,
                "iterations": res.iterations,
                "model_calls": res.model_calls,
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "wall_time_sec": res.wall_time_sec,
                "total_cost_usd": res.total_cost_usd,
                "failure_category": res.failure_category.value,
                "error_summary": res.error_summary,
                "edited_files": [e.path for e in res.applied_edits],
            },
            indent=2,
        )
    )
    return 0 if res.success else 1


def _cmd_exp_live(args: argparse.Namespace) -> int:
    registry = build_live_registry(
        provider=args.provider,
        small_model=args.small_model,
        medium_model=args.medium_model or None,
        strong_model=args.strong_model,
        base_url=args.base_url,
    )
    report = run_live_routing_benchmark(
        registry=registry,
        output_dir=Path(args.out),
        policies=tuple(args.policies),
        task_limit=args.limit or None,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
