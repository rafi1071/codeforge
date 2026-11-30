"""Pluggable model adapters and token-efficient prompting utilities."""

from codeforge.models.adapters import (
    GeminiAPIAdapter,
    OllamaAdapter,
    OpenAICompatibleAdapter,
    ScriptedModelAdapter,
    TieredModelRegistry,
    TransformersGPUAdapter,
)
from codeforge.models.base import ModelAdapter, ModelRequest, ModelResponse
from codeforge.models.prompts import SYSTEM_PROMPT, build_initial_prompt, build_repair_prompt

__all__ = [
    "GeminiAPIAdapter",
    "ModelAdapter",
    "ModelRequest",
    "ModelResponse",
    "OllamaAdapter",
    "OpenAICompatibleAdapter",
    "SYSTEM_PROMPT",
    "ScriptedModelAdapter",
    "TieredModelRegistry",
    "TransformersGPUAdapter",
    "build_initial_prompt",
    "build_repair_prompt",
]
