"""Stage 5 GRPO + LoRA self-training launcher for cloud GPUs (Unsloth / TRL + PEFT)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codeforge.learning.dataset_builder import score_completion_reward


@dataclass(frozen=True)
class GRPOTrainConfig:
    """Hyperparameters sized for free 15 GB cloud GPUs (T4 / P100)."""

    base_model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    dataset_jsonl: Path = Path("research/results_live/datasets/grpo_prompts.jsonl")
    output_dir: Path = Path("checkpoints/codeforge_grpo_lora")
    max_steps: int = 100
    learning_rate: float = 5e-6
    num_generations: int = 4
    max_prompt_length: int = 2048
    max_completion_length: int = 1024
    lora_rank: int = 16
    use_sandbox: bool = True
    default_test_command: tuple[str, ...] = ()


def build_grpo_reward_fn(cfg: GRPOTrainConfig, workspace_root: Path):
    """Create a TRL-compatible GRPO reward callable backed by CODEFORGE static gate + sandbox."""

    def codeforge_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
        test_commands = kwargs.get("test_command") or []
        expected_files_col = kwargs.get("expected_files") or []
        rewards: list[float] = []
        for idx, comp in enumerate(completions):
            text = comp[0]["content"] if isinstance(comp, list) and comp else str(comp)
            row_cmd = (
                list(test_commands[idx])
                if idx < len(test_commands) and test_commands[idx]
                else list(cfg.default_test_command)
            )
            row_targets = (
                list(expected_files_col[idx])
                if idx < len(expected_files_col) and expected_files_col[idx]
                else None
            )
            rewards.append(
                score_completion_reward(
                    text,
                    workspace_root,
                    test_command=row_cmd or None,
                    use_sandbox=cfg.use_sandbox and bool(row_cmd),
                    default_targets=row_targets,
                )
            )
        return rewards

    return codeforge_reward_func


def train_grpo(cfg: GRPOTrainConfig, workspace_root: Path) -> Path:
    """Run Group Relative Policy Optimization using CODEFORGE's static+execution reward signal."""
    if not cfg.dataset_jsonl.exists():
        raise FileNotFoundError(f"GRPO dataset not found: {cfg.dataset_jsonl}")

    rows = [json.loads(ln) for ln in cfg.dataset_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        raise ValueError("GRPO dataset is empty; collect verified trajectories first.")

    # Lazy-import heavy RL packages so CPU-only environments stay fast and dependency-free
    from datasets import Dataset  # type: ignore
    from trl import GRPOConfig, GRPOTrainer  # type: ignore

    model, tokenizer = _load_lora_model(cfg)
    train_ds = Dataset.from_list(
        [
            {
                "prompt": r["prompt"],
                "task_id": r.get("task_id", ""),
                "test_command": r.get("test_command") or [],
                "expected_files": r.get("expected_files") or [],
            }
            for r in rows
        ]
    )
    codeforge_reward_func = build_grpo_reward_fn(cfg, workspace_root)

    grpo_args = GRPOConfig(
        output_dir=str(cfg.output_dir),
        learning_rate=cfg.learning_rate,
        num_generations=cfg.num_generations,
        max_prompt_length=cfg.max_prompt_length,
        max_completion_length=cfg.max_completion_length,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        logging_steps=5,
        save_steps=50,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=codeforge_reward_func,
        args=grpo_args,
        train_dataset=train_ds,
    )
    trainer.train()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(cfg.output_dir))
    return cfg.output_dir


def _load_lora_model(cfg: GRPOTrainConfig) -> tuple[Any, Any]:
    """Load 4-bit LoRA model via Unsloth if installed, otherwise PEFT + Transformers."""
    try:
        from unsloth import FastLanguageModel  # type: ignore

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg.base_model,
            max_seq_length=cfg.max_prompt_length + cfg.max_completion_length,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.lora_rank,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_alpha=cfg.lora_rank,
        )
        return model, tokenizer
    except ImportError:
        from peft import LoraConfig, get_peft_model  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(cfg.base_model, device_map="auto")
        lora_cfg = LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_rank, task_type="CAUSAL_LM")
        return get_peft_model(base, lora_cfg), tokenizer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 5 CODEFORGE GRPO trainer")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--dataset", default="research/results_live/datasets/grpo_prompts.jsonl")
    parser.add_argument("--out", default="checkpoints/codeforge_grpo_lora")
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-prompt-length", type=int, default=2048)
    parser.add_argument("--max-completion-length", type=int, default=1024)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--no-sandbox", action="store_true", help="Disable sandboxed unit-test execution during reward scoring")
    args = parser.parse_args(argv)

    cfg = GRPOTrainConfig(
        base_model=args.base_model,
        dataset_jsonl=Path(args.dataset),
        output_dir=Path(args.out),
        max_steps=args.max_steps,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        lora_rank=args.lora_rank,
        use_sandbox=not args.no_sandbox,
    )
    out = train_grpo(cfg, Path(args.workspace).resolve())
    print(f"Saved Stage-5 GRPO LoRA weights to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
