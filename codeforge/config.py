"""Configuration, hardware profiling, and compute cost models for CODEFORGE."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelTierConfig:
    """Cost and capability configuration for a reasoning tier."""

    name: str
    provider: str  # "deterministic", "mock", "ollama", "openai_compat", "gemini"
    model_id: str
    input_cost_per_1m: float
    output_cost_per_1m: float
    max_context_tokens: int = 8192
    base_url: str = ""
    api_key_env: str = ""
    local_ram_mb_required: int = 0


@dataclass(frozen=True)
class HardwareProfile:
    """Detected host hardware capabilities used to constrain local execution."""

    os_name: str
    cpu_cores_logical: int
    total_ram_gb: float
    has_dedicated_gpu: bool
    recommended_local_max_params_b: float
    recommended_max_workers: int

    @classmethod
    def detect(cls) -> HardwareProfile:
        """Inspect host CPU, RAM, and OS without requiring external GPU libraries."""
        ram_gb = 8.0
        try:
            import psutil  # type: ignore

            ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
        except Exception:
            pass

        logical = os.cpu_count() or 2
        # Conservative local model sizing on CPU-only laptops (keep >=4GB for OS + sandbox)
        if ram_gb <= 8.5:
            max_params_b = 1.5
            max_workers = min(2, max(1, logical // 2))
        elif ram_gb <= 16.5:
            max_params_b = 7.0
            max_workers = min(4, max(1, logical // 2))
        else:
            max_params_b = 14.0
            max_workers = min(6, max(2, logical // 2))

        return cls(
            os_name=platform.system(),
            cpu_cores_logical=logical,
            total_ram_gb=ram_gb,
            has_dedicated_gpu=False,
            recommended_local_max_params_b=max_params_b,
            recommended_max_workers=max_workers,
        )


DEFAULT_TIERS: dict[str, ModelTierConfig] = {
    "deterministic_tool": ModelTierConfig(
        name="deterministic_tool",
        provider="deterministic",
        model_id="ast-refactor-v1",
        input_cost_per_1m=0.0,
        output_cost_per_1m=0.0,
        max_context_tokens=0,
    ),
    "small_model": ModelTierConfig(
        name="small_model",
        provider="openai_compat",
        model_id="qwen2.5-coder:1.5b",
        input_cost_per_1m=0.05,
        output_cost_per_1m=0.10,
        max_context_tokens=8192,
        local_ram_mb_required=1800,
    ),
    "medium_model": ModelTierConfig(
        name="medium_model",
        provider="openai_compat",
        model_id="qwen2.5-coder:7b",
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.30,
        max_context_tokens=16384,
        local_ram_mb_required=5500,
    ),
    "strong_model": ModelTierConfig(
        name="strong_model",
        provider="openai_compat",
        model_id="qwen2.5-coder:32b",
        input_cost_per_1m=0.80,
        output_cost_per_1m=1.60,
        max_context_tokens=32768,
        local_ram_mb_required=22000,
    ),
}


@dataclass
class CodeforgeConfig:
    """Top-level runtime configuration for a CODEFORGE workspace."""

    workspace_root: Path
    state_dir: Path | None = None
    max_repair_iterations: int = 4
    beam_width: int = 2
    sandbox_timeout_seconds: float = 15.0
    max_context_tokens: int = 4096
    context_strategy: str = "structural_graph"  # "sequential" | "keyword" | "structural_graph"
    routing_policy: str = "adaptive_bandit"     # "always_strong" | "always_small" | "small_with_tools" | "rule" | "adaptive_bandit"
    enable_static_gate: bool = True
    allow_escalation: bool = True
    prefer_docker_sandbox: bool = False
    include_repo_map: bool = True
    enable_dynamic_context_expansion: bool = True
    enable_strategy_bandit: bool = True
    enable_adversarial_tests: bool = True
    enable_memory: bool = True
    log_trajectories: bool = True
    execution_cost_per_cpu_sec: float = 0.00002
    tiers: dict[str, ModelTierConfig] = field(default_factory=lambda: dict(DEFAULT_TIERS))

    def resolved_state_dir(self) -> Path:
        """Return directory for SQLite index, memory DB, and trajectory logs."""
        target = self.state_dir or (self.workspace_root / ".codeforge")
        target.mkdir(parents=True, exist_ok=True)
        return target
