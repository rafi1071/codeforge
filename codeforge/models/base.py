"""Model adapter abstractions and token/cost accounting structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from codeforge.core.state import StrategyTier


@dataclass(frozen=True)
class ModelRequest:
    """Normalized prompt request sent to a model adapter."""

    task_id: str
    tier: StrategyTier
    system_prompt: str
    user_prompt: str
    max_tokens: int = 1500
    temperature: float = 0.2
    attempt: int = 0
    feedback: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelResponse:
    """Normalized model output with measured token, latency, and cost telemetry."""

    raw_text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_sec: float
    model_id: str
    reasoning_trace: str = ""


class ModelAdapter(ABC):
    """Abstract interface implemented by local, remote, and simulated model providers."""

    @abstractmethod
    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate candidate code edits for the given ModelRequest."""
