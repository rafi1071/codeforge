"""Model adapters for cloud GPUs (Transformers), APIs (OpenAI-compat, Gemini), Ollama, and tests."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, TypeVar

from codeforge.config import ModelTierConfig
from codeforge.core.state import StrategyTier
from codeforge.execution.patcher import extract_reasoning_text
from codeforge.models.base import ModelAdapter, ModelRequest, ModelResponse
from codeforge.repository.retriever import estimate_tokens


_T = TypeVar("_T")
_TRANSIENT_MARKERS = ("429", "503", "resource_exhausted", "unavailable", "rate limit", "too many requests", "timed out")
_RETRY_DELAY_RE = re.compile(r"(?:retryDelay['\":\s]+|try again in\s+)([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)


def _retry_transient(fn: Callable[[], _T], delays: tuple[float, ...] = (4.0, 10.0, 20.0)) -> _T:
    """Retry transient rate-limit/5xx API errors while failing immediately on permanent or daily-quota errors."""
    for idx, base_wait in enumerate((*delays, None)):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            low = msg.lower()
            is_daily_quota = "per day" in low or "perday" in low
            m = _RETRY_DELAY_RE.search(msg)
            parsed_delay = float(m.group(1)) if m else None
            is_transient = (not is_daily_quota) and (parsed_delay is None or parsed_delay <= 120.0) and any(
                marker in low for marker in _TRANSIENT_MARKERS
            )
            if base_wait is None or not is_transient or idx >= len(delays):
                raise
            sleep_sec = min(max(parsed_delay, base_wait), 30.0) if parsed_delay is not None else base_wait
            time.sleep(sleep_sec)
    raise RuntimeError("Unreachable retry loop exit")


def _post_json(req: urllib.request.Request, timeout_sec: float) -> dict[str, Any]:
    """POST JSON request with HTTP error body extraction and transient retry."""
    def _send() -> dict[str, Any]:
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"HTTP {exc.code} from {req.full_url}: {detail or exc.reason}") from exc

    return _retry_transient(_send)


def _compute_token_cost(cfg: ModelTierConfig, in_tok: int, out_tok: int) -> float:
    return round(
        (in_tok / 1_000_000.0) * cfg.input_cost_per_1m
        + (out_tok / 1_000_000.0) * cfg.output_cost_per_1m,
        8,
    )


def _extract_reasoning(raw: str) -> str:
    return extract_reasoning_text(raw)


class OpenAICompatibleAdapter(ModelAdapter):
    """Calls any /v1/chat/completions endpoint (Together, OpenRouter, DeepSeek, llama-server, vLLM)."""

    def __init__(self, tier_cfg: ModelTierConfig, timeout_sec: float = 60.0) -> None:
        self.cfg = tier_cfg
        self.timeout_sec = timeout_sec

    def generate(self, request: ModelRequest) -> ModelResponse:
        base_url = (self.cfg.base_url or os.environ.get("CODEFORGE_API_BASE", "")).rstrip("/")
        if not base_url:
            raise RuntimeError(f"No base_url configured for OpenAICompatibleAdapter ({self.cfg.model_id})")
        api_key = (
            (os.environ.get(self.cfg.api_key_env, "") if self.cfg.api_key_env else "")
            or os.environ.get("CODEFORGE_API_KEY", "")
            or os.environ.get("OPENROUTER_API_KEY", "")
            or os.environ.get("OPENAI_API_KEY", "")
            or os.environ.get("AWS_BEARER_TOKEN_BEDROCK", "")
        )

        url = f"{base_url}/v1/chat/completions" if not base_url.endswith("/v1") else f"{base_url}/chat/completions"
        payload = {
            "model": self.cfg.model_id,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "max_tokens": max(request.max_tokens, 6144),
            "temperature": request.temperature,
        }
        headers = {"Content-Type": "application/json", "User-Agent": "codeforge/0.1"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        body = _post_json(req, self.timeout_sec)
        latency = round(time.perf_counter() - t0, 4)

        content = body["choices"][0]["message"].get("content") or ""
        usage = body.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or estimate_tokens(request.system_prompt + request.user_prompt))
        out_tok = int(usage.get("completion_tokens") or estimate_tokens(content))
        raw_cost = usage.get("cost")
        cost = float(raw_cost) if isinstance(raw_cost, (int, float)) else _compute_token_cost(self.cfg, in_tok, out_tok)
        return ModelResponse(
            raw_text=content,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            latency_sec=latency,
            model_id=self.cfg.model_id,
            reasoning_trace=_extract_reasoning(content),
        )


class GeminiAPIAdapter(ModelAdapter):
    """Calls Google Gemini API via google-genai (if installed) using GEMINI_API_KEY."""

    def __init__(self, tier_cfg: ModelTierConfig, api_key_env: str = "GEMINI_API_KEY") -> None:
        self.cfg = tier_cfg
        self.api_key_env = tier_cfg.api_key_env or api_key_env
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai  # type: ignore

            api_key = os.environ.get(self.api_key_env, "")
            if not api_key:
                raise RuntimeError(f"Missing environment variable {self.api_key_env} for GeminiAPIAdapter")
            self._client = genai.Client(api_key=api_key)
        return self._client

    def generate(self, request: ModelRequest) -> ModelResponse:
        client = self._get_client()
        t0 = time.perf_counter()
        gen_cfg: dict[str, Any] = {
            "system_instruction": request.system_prompt,
            "temperature": request.temperature,
            "max_output_tokens": max(request.max_tokens, 16384),
        }
        low_model = self.cfg.model_id.lower()
        if "gemini-3" in low_model:
            gen_cfg["thinking_config"] = {"thinking_level": "LOW"}
        elif "gemini-2.5" in low_model:
            gen_cfg["thinking_config"] = {"thinking_budget": 1024}
        try:
            resp = _retry_transient(
                lambda: client.models.generate_content(
                    model=self.cfg.model_id,
                    contents=request.user_prompt,
                    config=gen_cfg,
                )
            )
        except Exception as exc:
            msg = str(exc)
            if "404" in msg or "not_found" in msg.lower():
                avail = self._list_available_models(client)
                if avail:
                    raise RuntimeError(f"{msg} | Available Gemini models: {', '.join(avail)}") from exc
            raise
        latency = round(time.perf_counter() - t0, 4)
        try:
            content = getattr(resp, "text", "") or ""
        except Exception:
            content = ""
        part_note = ""
        if not content:
            try:
                cands = getattr(resp, "candidates", None) or []
                parts = getattr(getattr(cands[0], "content", None), "parts", None) or [] if cands else []
                kinds = [
                    "function_call" if getattr(p, "function_call", None) else ("thought" if getattr(p, "thought", False) else "other")
                    for p in parts
                ]
                if kinds:
                    part_note = f"[empty text; parts={kinds}]"
            except Exception:
                part_note = "[empty text]"
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or estimate_tokens(request.user_prompt))
        cand_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        thought_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
        out_tok = (cand_tok + thought_tok) or estimate_tokens(content)
        return ModelResponse(
            raw_text=content,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=_compute_token_cost(self.cfg, in_tok, out_tok),
            latency_sec=latency,
            model_id=self.cfg.model_id,
            reasoning_trace=_extract_reasoning(content) or part_note,
        )

    @staticmethod
    def _list_available_models(client: Any, limit: int = 12) -> list[str]:
        try:
            names: list[str] = []
            for m in client.models.list():
                actions = getattr(m, "supported_actions", None) or []
                if actions and "generateContent" not in actions:
                    continue
                name = str(getattr(m, "name", "") or "").removeprefix("models/")
                if name:
                    names.append(name)
                if len(names) >= limit:
                    break
            return names
        except Exception:
            return []


class OllamaAdapter(ModelAdapter):
    """Calls a local Ollama runtime via /api/chat."""

    def __init__(self, tier_cfg: ModelTierConfig, host: str = "http://127.0.0.1:11434", timeout_sec: float = 120.0) -> None:
        self.cfg = tier_cfg
        self.host = (tier_cfg.base_url or host).rstrip("/")
        self.timeout_sec = timeout_sec

    def generate(self, request: ModelRequest) -> ModelResponse:
        payload = {
            "model": self.cfg.model_id,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "stream": False,
            "options": {"temperature": request.temperature, "num_predict": request.max_tokens},
        }
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        body = _post_json(req, self.timeout_sec)
        latency = round(time.perf_counter() - t0, 4)

        content = body.get("message", {}).get("content", "")
        in_tok = int(body.get("prompt_eval_count") or estimate_tokens(request.user_prompt))
        out_tok = int(body.get("eval_count") or estimate_tokens(content))
        return ModelResponse(
            raw_text=content,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=_compute_token_cost(self.cfg, in_tok, out_tok),
            latency_sec=latency,
            model_id=self.cfg.model_id,
            reasoning_trace=_extract_reasoning(content),
        )


class TransformersGPUAdapter(ModelAdapter):
    """Runs open-weight Hugging Face models on Colab/Kaggle cloud GPUs (with optional 4-bit quantization)."""

    def __init__(
        self,
        tier_cfg: ModelTierConfig,
        load_in_4bit: bool = True,
        lora_adapter_path: str | None = None,
    ) -> None:
        self.cfg = tier_cfg
        self.load_in_4bit = load_in_4bit
        self.lora_adapter_path = lora_adapter_path
        self._tokenizer: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is not None and self._tokenizer is not None:
            return self._tokenizer, self._model

        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_id)
        kwargs: dict[str, Any] = {"device_map": "auto"}
        if torch.cuda.is_available() and self.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig  # type: ignore

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
            except Exception:
                kwargs["torch_dtype"] = torch.float16
        elif torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.float16

        model = AutoModelForCausalLM.from_pretrained(self.cfg.model_id, **kwargs)
        if self.lora_adapter_path:
            from peft import PeftModel  # type: ignore

            model = PeftModel.from_pretrained(model, self.lora_adapter_path)
        model.eval()
        self._tokenizer = tokenizer
        self._model = model
        return tokenizer, model

    def generate(self, request: ModelRequest) -> ModelResponse:
        import torch  # type: ignore

        tokenizer, model = self._ensure_loaded()
        messages = [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.user_prompt},
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_text = f"{request.system_prompt}\n\n{request.user_prompt}"

        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        in_tok = int(inputs["input_ids"].shape[1])

        t0 = time.perf_counter()
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        with torch.no_grad():
            do_sample = request.temperature > 0.05
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": min(request.max_tokens, 768),
                "do_sample": do_sample,
                "pad_token_id": pad_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = request.temperature
            output_ids = model.generate(**inputs, **gen_kwargs)
        latency = round(time.perf_counter() - t0, 4)

        new_tokens = output_ids[0][in_tok:]
        out_tok = int(new_tokens.shape[0])
        content = tokenizer.decode(new_tokens, skip_special_tokens=True)
        return ModelResponse(
            raw_text=content,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=_compute_token_cost(self.cfg, in_tok, out_tok),
            latency_sec=latency,
            model_id=self.cfg.model_id,
            reasoning_trace=_extract_reasoning(content),
        )


class ScriptedModelAdapter(ModelAdapter):
    """Deterministic handler adapter used for reproducible tests and calibrated research simulations."""

    def __init__(
        self,
        tier_cfg: ModelTierConfig,
        responder: Callable[[ModelRequest], str],
        simulated_latency_sec: float = 0.005,
    ) -> None:
        self.cfg = tier_cfg
        self.responder = responder
        self.simulated_latency_sec = simulated_latency_sec

    def generate(self, request: ModelRequest) -> ModelResponse:
        raw_text = self.responder(request)
        in_tok = estimate_tokens(request.system_prompt + "\n" + request.user_prompt)
        out_tok = estimate_tokens(raw_text)
        return ModelResponse(
            raw_text=raw_text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=_compute_token_cost(self.cfg, in_tok, out_tok),
            latency_sec=self.simulated_latency_sec,
            model_id=self.cfg.model_id,
            reasoning_trace=_extract_reasoning(raw_text),
        )


class TieredModelRegistry:
    """Maps StrategyTier values to concrete ModelAdapter instances."""

    def __init__(self, adapters: dict[StrategyTier, ModelAdapter]) -> None:
        self._adapters = dict(adapters)

    def get(self, tier: StrategyTier) -> ModelAdapter:
        """Return adapter configured for tier or raise KeyError if unconfigured."""
        if tier not in self._adapters:
            raise KeyError(f"No ModelAdapter registered for tier {tier.value}")
        return self._adapters[tier]

    def has(self, tier: StrategyTier) -> bool:
        """Check whether tier has a registered model adapter."""
        return tier in self._adapters
