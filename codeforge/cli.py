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
from codeforge.evaluation.ablation import run_four_way_ablation
from codeforge.evaluation.experiments import run_retrieval_experiment, run_routing_experiment, save_experiment_report
from codeforge.evaluation.live_benchmark import build_live_registry, run_live_routing_benchmark
from codeforge.evaluation.oss_benchmark import load_oss_tasks_jsonl, run_oss_ablation
from codeforge.learning.dataset_builder import export_training_datasets
from codeforge.server import serve_http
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

    p_eret = sub.add_parser("exp-retrieval", help="Run Experiment 1: Sequential vs Keyword vs Structural Graph")
    p_eret.add_argument("--suite", default="cee_mini", choices=["cee_mini", "cee_pro"])

    sub.add_parser("exp-routing", help="Run Experiment 2: Adaptive Routing vs Fixed Baselines (simulation)")

    p_abl = sub.add_parser("exp-ablation", help="Run 4-Way Thesis Ablation (Raw Strong vs Raw Small vs CODEFORGE)")
    p_abl.add_argument("--suite", default="cee_20", choices=["cee_mini", "cee_pro", "cee_20"])
    p_abl.add_argument("--provider", default="simulated", choices=["simulated", "transformers", "ollama", "openai_compat", "gemini"])
    p_abl.add_argument("--small-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    p_abl.add_argument("--strong-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    p_abl.add_argument("--base-url", default="")
    p_abl.add_argument("--limit", type=int, default=0)
    p_abl.add_argument("--out", default="research/results")

    p_srv = sub.add_parser("serve", help="Start headless CODEFORGE Coding Engine HTTP API server")
    p_srv.add_argument("--path", default=".", help="Workspace root path")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--provider", default="deterministic", choices=["deterministic", "ollama", "openai_compat", "transformers", "gemini"])
    p_srv.add_argument("--model", default="qwen2.5-coder:1.5b")
    p_srv.add_argument("--base-url", default="")

    p_ds = sub.add_parser("export-dataset", help="Convert trajectories.jsonl into SFT & GRPO training datasets")
    p_ds.add_argument("--in", dest="input_jsonl", default=".codeforge/trajectories.jsonl")
    p_ds.add_argument("--out", default="research/results_live/datasets")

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

    p_oss = sub.add_parser("exp-oss", help="Run 4-way ablation on external SWE-bench/git JSONL tasks")
    p_oss.add_argument("--tasks", default="research/oss_tasks.jsonl", help="Path to OSS tasks JSONL file")
    p_oss.add_argument("--provider", required=True, choices=["transformers", "ollama", "openai_compat", "gemini"])
    p_oss.add_argument("--small-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    p_oss.add_argument("--strong-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    p_oss.add_argument("--base-url", default="")
    p_oss.add_argument("--limit", type=int, default=0)
    p_oss.add_argument("--docker", action="store_true", help="Prefer hardened Docker containers when available")
    p_oss.add_argument("--out", default="research/results_oss")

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
        print(json.dumps([vars(m) for m in run_retrieval_experiment(suite=args.suite)], indent=2))
        return 0
    if args.command == "exp-routing":
        print(json.dumps(run_routing_experiment(), indent=2))
        return 0
    if args.command == "exp-ablation":
        return _cmd_exp_ablation(args)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "export-dataset":
        summary = export_training_datasets(Path(args.input_jsonl), Path(args.out))
        print(json.dumps(vars(summary), indent=2))
        return 0
    if args.command == "exp-live":
        return _cmd_exp_live(args)
    if args.command == "exp-report":
        report_path = save_experiment_report(Path(args.out))
        print(f"Wrote experiment report to {report_path}")
        return 0
    if args.command == "exp-oss":
        return _cmd_exp_oss(args)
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
    single_adapter = None
    if args.provider == "ollama":
        t_cfg = ModelTierConfig(
            name="small_model",
            provider="ollama",
            model_id=args.model,
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
            base_url=args.base_url or "http://127.0.0.1:11434",
        )
        single_adapter = OllamaAdapter(t_cfg)
    elif args.provider == "openai_compat":
        t_cfg = ModelTierConfig(
            name="small_model",
            provider="openai_compat",
            model_id=args.model,
            input_cost_per_1m=DEFAULT_TIERS["small_model"].input_cost_per_1m,
            output_cost_per_1m=DEFAULT_TIERS["small_model"].output_cost_per_1m,
            base_url=args.base_url,
        )
        single_adapter = OpenAICompatibleAdapter(t_cfg)
    elif args.provider == "transformers":
        t_cfg = ModelTierConfig(
            name="small_model",
            provider="transformers",
            model_id=args.model,
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
        )
        single_adapter = TransformersGPUAdapter(t_cfg)
    elif args.provider == "gemini":
        t_cfg = ModelTierConfig(
            name="small_model",
            provider="gemini",
            model_id=args.model,
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
            api_key_env="GEMINI_API_KEY",
        )
        single_adapter = GeminiAPIAdapter(t_cfg)

    if single_adapter is not None:
        adapters = {
            StrategyTier.SMALL_MODEL: single_adapter,
            StrategyTier.MEDIUM_MODEL: single_adapter,
            StrategyTier.STRONG_MODEL: single_adapter,
        }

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


def _verify_live_calls_made(report: dict[str, object]) -> int:
    """Fail loudly when any live benchmark configuration executes zero model calls."""
    summaries = report.get("summaries")
    if isinstance(summaries, list) and summaries and report.get("tasks_count"):
        zero_cfgs = [
            str(s.get("label", "?"))
            for s in summaries
            if isinstance(s, dict) and float(s.get("mean_model_calls", 0.0)) == 0.0
        ]
        if zero_cfgs:
            detail = report.get("first_error") or "0 model calls recorded."
            print(
                f"[error] Live model execution failed for {', '.join(zero_cfgs)}: {detail}",
                file=sys.stderr,
                flush=True,
            )
            return 1
    return 0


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
    return _verify_live_calls_made(report)


def _cmd_exp_ablation(args: argparse.Namespace) -> int:
    registry = None
    if args.provider != "simulated":
        registry = build_live_registry(
            provider=args.provider,
            small_model=args.small_model,
            strong_model=args.strong_model,
            base_url=args.base_url,
        )
    report = run_four_way_ablation(
        suite=args.suite,
        registry=registry,
        output_dir=Path(args.out),
        task_limit=args.limit or None,
    )
    print(json.dumps(report, indent=2))
    return _verify_live_calls_made(report) if args.provider != "simulated" else 0


def _cmd_exp_oss(args: argparse.Namespace) -> int:
    instances = load_oss_tasks_jsonl(Path(args.tasks))
    if args.limit:
        instances = instances[: args.limit]
    registry = build_live_registry(
        provider=args.provider,
        small_model=args.small_model,
        strong_model=args.strong_model,
        base_url=args.base_url,
    )
    report = run_oss_ablation(
        instances=instances,
        registry=registry,
        output_dir=Path(args.out),
        prefer_docker_sandbox=bool(args.docker),
    )
    print(json.dumps(report, indent=2))
    return _verify_live_calls_made(report)


def _cmd_serve(args: argparse.Namespace) -> int:
    adapters = {}
    if args.provider == "ollama":
        adapters[StrategyTier.SMALL_MODEL] = OllamaAdapter(
            ModelTierConfig("small_model", "ollama", args.model, 0.0, 0.0, base_url=args.base_url or "http://127.0.0.1:11434")
        )
    elif args.provider == "openai_compat":
        adapters[StrategyTier.SMALL_MODEL] = OpenAICompatibleAdapter(
            ModelTierConfig("small_model", "openai_compat", args.model, DEFAULT_TIERS["small_model"].input_cost_per_1m, DEFAULT_TIERS["small_model"].output_cost_per_1m, base_url=args.base_url)
        )
    elif args.provider == "transformers":
        adapters[StrategyTier.SMALL_MODEL] = TransformersGPUAdapter(
            ModelTierConfig("small_model", "transformers", args.model, 0.0, 0.0)
        )
    elif args.provider == "gemini":
        adapters[StrategyTier.SMALL_MODEL] = GeminiAPIAdapter(
            ModelTierConfig("small_model", "gemini", args.model, 0.0, 0.0, api_key_env="GEMINI_API_KEY")
        )
    print(f"Starting CODEFORGE Engine on http://{args.host}:{args.port} (workspace={Path(args.path).resolve()})")
    serve_http(Path(args.path), host=args.host, port=args.port, registry=TieredModelRegistry(adapters))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
