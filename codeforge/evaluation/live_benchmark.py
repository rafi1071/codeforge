"""Live evaluation runner for real open-weight cloud GPU and API model tiers."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from codeforge.config import DEFAULT_TIERS, CodeforgeConfig, ModelTierConfig
from codeforge.core.orchestrator import Orchestrator
from codeforge.core.state import StrategyTier
from codeforge.evaluation.benchmark_suite import CEEMiniBenchmark
from codeforge.evaluation.metrics import BenchmarkSummary, summarize_task_results
from codeforge.models.adapters import (
    GeminiAPIAdapter,
    OllamaAdapter,
    OpenAICompatibleAdapter,
    TieredModelRegistry,
    TransformersGPUAdapter,
)
from codeforge.models.base import ModelAdapter


def _infer_tier_pricing(provider: str, model_id: str, base_cfg: ModelTierConfig) -> tuple[float, float]:
    """Use realistic per-1M token USD pricing for well-known cloud API models."""
    low = model_id.lower()
    if provider in ("gemini", "openai_compat"):
        if "gemini-3.5-flash-lite" in low:
            return 0.30, 2.50
        if "gemini-3.8-flash" in low:
            return 0.75, 3.75
        if "gemini-3.6-flash" in low or "gemini-3-flash" in low:
            return 0.50, 3.00
        if "gemini-3.1-pro" in low or "gemini-3-pro" in low:
            return 2.00, 12.00
        if "gemini-2.5-pro" in low:
            return 1.25, 10.00
        if "gemini-2.5-flash" in low or "gemini-2.0-flash" in low:
            return 0.15, 0.60
        if "claude" in low and "opus" in low:
            return 5.00, 25.00
        if "claude" in low and ("sonnet" in low or "3.5" in low or "3.7" in low or "4" in low):
            return 3.00, 15.00
        if "gpt-4o-mini" in low or "gpt-5-mini" in low:
            return 0.15, 0.60
        if "gpt-4o" in low or "gpt-5" in low or "o3" in low:
            return 2.50, 10.00
        if "gpt-oss-120b" in low:
            return 0.15, 0.75
        if "gpt-oss-20b" in low:
            return 0.10, 0.50
        if "llama-3.1-8b" in low or "llama3-8b" in low:
            return 0.05, 0.08
        if "llama-3.3-70b" in low or "qwen" in low:
            return 0.59, 0.79
        if "deepseek" in low:
            return 0.27, 1.10
    return base_cfg.input_cost_per_1m, base_cfg.output_cost_per_1m


def build_live_registry(
    provider: str,
    small_model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    medium_model: str | None = None,
    strong_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
    base_url: str = "",
    load_in_4bit: bool = True,
    small_adapter_path: str | None = None,
) -> TieredModelRegistry:
    """Build a live TieredModelRegistry using cloud GPUs, Ollama, or remote APIs."""
    specs = {
        StrategyTier.SMALL_MODEL: (small_model, DEFAULT_TIERS["small_model"], small_adapter_path),
        StrategyTier.MEDIUM_MODEL: (medium_model or strong_model, DEFAULT_TIERS["medium_model"], None),
        StrategyTier.STRONG_MODEL: (strong_model, DEFAULT_TIERS["strong_model"], None),
    }

    adapter_cache: dict[tuple[str, str, str | None], ModelAdapter] = {}
    adapters: dict[StrategyTier, ModelAdapter] = {}

    for tier, (model_id, base_cfg, adapter_path) in specs.items():
        cache_key = (provider, model_id, adapter_path)
        if cache_key in adapter_cache:
            adapters[tier] = adapter_cache[cache_key]
            continue

        in_cost, out_cost = _infer_tier_pricing(provider, model_id, base_cfg)
        cfg = ModelTierConfig(
            name=base_cfg.name,
            provider=provider,
            model_id=model_id,
            input_cost_per_1m=in_cost,
            output_cost_per_1m=out_cost,
            max_context_tokens=base_cfg.max_context_tokens,
            base_url=base_url,
            api_key_env=base_cfg.api_key_env,
        )
        adapter = _instantiate_adapter(
            provider, cfg, load_in_4bit=load_in_4bit, lora_adapter_path=adapter_path
        )
        adapter_cache[cache_key] = adapter
        adapters[tier] = adapter

    return TieredModelRegistry(adapters)


def _instantiate_adapter(
    provider: str,
    cfg: ModelTierConfig,
    load_in_4bit: bool,
    lora_adapter_path: str | None = None,
) -> ModelAdapter:
    if provider == "transformers":
        return TransformersGPUAdapter(
            cfg, load_in_4bit=load_in_4bit, lora_adapter_path=lora_adapter_path
        )
    if provider == "ollama":
        return OllamaAdapter(cfg)
    if provider == "openai_compat":
        return OpenAICompatibleAdapter(cfg)
    if provider == "gemini":
        return GeminiAPIAdapter(cfg)
    raise ValueError(f"Unsupported live provider: {provider!r}")


def run_live_routing_benchmark(
    registry: TieredModelRegistry,
    output_dir: Path,
    policies: tuple[str, ...] = ("always_strong", "always_small", "rule", "adaptive_bandit"),
    task_limit: int | None = None,
    max_repair_iterations: int = 3,
    beam_width: int = 1,
) -> dict[str, object]:
    """Run CEE-Mini with real LLM adapters, collect metrics, and aggregate verified trajectories."""
    bench = CEEMiniBenchmark()
    tasks = bench.tasks()[:task_limit] if task_limit else bench.tasks()
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_traj = output_dir / "trajectories.jsonl"
    if combined_traj.exists():
        combined_traj.unlink()

    summaries: list[BenchmarkSummary] = []
    per_policy_tasks: dict[str, list[dict[str, object]]] = {}

    for policy in policies:
        with tempfile.TemporaryDirectory(prefix=f"codeforge_live_{policy}_") as tmp:
            repo_dir = Path(tmp) / "repo"
            state_dir = Path(tmp) / "state"
            bench.create_workspace(repo_dir)

            cfg = CodeforgeConfig(
                workspace_root=repo_dir,
                state_dir=state_dir,
                routing_policy=policy,
                context_strategy="structural_graph",
                max_context_tokens=1600,
                max_repair_iterations=max_repair_iterations,
                beam_width=beam_width,
                enable_adversarial_tests=False,
                log_trajectories=True,
            )
            with Orchestrator(cfg, registry=registry) as orch:
                results = [orch.solve(bt.spec, apply_to_workspace=False) for bt in tasks]

            summaries.append(summarize_task_results(policy, results))
            per_policy_tasks[policy] = [
                {
                    "task_id": r.task_id,
                    "success": r.success,
                    "strategy_used": r.strategy_used.value,
                    "escalations": r.escalations,
                    "iterations": r.iterations,
                    "model_calls": r.model_calls,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "total_cost_usd": r.total_cost_usd,
                    "wall_time_sec": r.wall_time_sec,
                    "failure_category": r.failure_category.value,
                    "error_summary": r.error_summary,
                }
                for r in results
            ]

            policy_traj = state_dir / "trajectories.jsonl"
            if policy_traj.exists():
                with combined_traj.open("a", encoding="utf-8") as dst, policy_traj.open("r", encoding="utf-8") as src:
                    shutil.copyfileobj(src, dst)

    first_error = next(
        (
            r_err
            for tasks_list in per_policy_tasks.values()
            for t in tasks_list
            for r_err in [t.get("error_summary")]
            if t.get("model_calls", 0) == 0 and r_err
        ),
        "",
    )
    report = {
        "mode": "live-model-execution",
        "tasks_count": len(tasks),
        "first_error": first_error or None,
        "summaries": [asdict(s) for s in summaries],
        "per_policy_tasks": per_policy_tasks,
        "trajectories_path": str(combined_traj),
    }
    (output_dir / "live_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
