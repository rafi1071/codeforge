"""Stage 5 dataset formatter and execution-verified GRPO reward scorer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codeforge.execution.patcher import parse_model_edits
from codeforge.execution.static_gate import StaticPruningGate
from codeforge.execution.test_runner import TestRunner
from codeforge.models.prompts import SYSTEM_PROMPT


@dataclass(frozen=True)
class DatasetBuildSummary:
    """Counts and output paths produced by Stage 5 trajectory export."""

    raw_records: int
    deduped_sft_examples: int
    grpo_prompts: int
    sft_path: str
    grpo_path: str
    dpo_pairs: int = 0
    dpo_path: str = ""


def format_edits_as_patch(edits: list[dict[str, Any]], reasoning: str = "") -> str:
    """Format verified edits as compact JSON/reasoning assistant completion."""
    payload = {
        "reasoning": reasoning or "Verified fix passing static gate and unit tests.",
        "edits": [
            {
                "path": str(e["path"]),
                "new_content": str(e["new_content"]),
                "rationale": str(e.get("rationale", "")),
            }
            for e in edits
        ],
    }
    return json.dumps(payload, indent=2)


def export_training_datasets(
    trajectories_jsonl: Path, output_dir: Path
) -> DatasetBuildSummary:
    """Convert trajectories.jsonl into deduplicated SFT, GRPO, and DPO datasets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sft_path = output_dir / "sft_train.jsonl"
    grpo_path = output_dir / "grpo_prompts.jsonl"
    dpo_path = output_dir / "dpo_pairs.jsonl"

    raw_lines = (
        [ln for ln in trajectories_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if trajectories_jsonl.exists()
        else []
    )

    seen_pairs: set[str] = set()
    seen_prompts: set[str] = set()
    seen_dpo: set[str] = set()
    sft_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    winners_by_task: dict[str, dict[str, Any]] = {}
    losers_by_task: dict[str, list[dict[str, Any]]] = {}

    for line in raw_lines:
        rec = json.loads(line)
        prompt = str(rec.get("prompt", "")).strip()
        task_id = str(rec.get("task_id", ""))
        edits = list(rec.get("verified_edits") or [])
        expected_files = [str(e["path"]) for e in edits] or [
            str(p) for p in (rec.get("target_files") or [])
        ]

        if prompt and expected_files:
            prompt_key = task_id or hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            if prompt_key not in seen_prompts:
                seen_prompts.add(prompt_key)
                grpo_rows.append(
                    {
                        "task_id": task_id,
                        "prompt": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        "expected_files": expected_files,
                        "test_command": list(rec.get("test_command") or []),
                    }
                )

        # Collect rejected candidate completions across both failing runs and multi-attempt rescues
        for tr in rec.get("candidate_traces", []):
            tr_edits = list(tr.get("edits") or [])
            if tr_edits and not tr.get("exec_passed"):
                losers_by_task.setdefault(task_id or prompt, []).append(
                    {
                        "strategy": str(tr.get("solution_strategy") or tr.get("tier") or ""),
                        "reason": str(tr.get("failure_category") or "failed"),
                        "completion": format_edits_as_patch(
                            tr_edits, reasoning=str(tr.get("reasoning_trace") or "Attempt failed.")
                        ),
                    }
                )

        if not rec.get("success") or not edits or not prompt:
            continue

        winning_trace = ""
        win_strategy = str(rec.get("solution_strategy") or rec.get("strategy_used") or "")
        for tr in rec.get("candidate_traces", []):
            if tr.get("exec_passed") and tr.get("reasoning_trace"):
                winning_trace = str(tr["reasoning_trace"])
                if tr.get("solution_strategy"):
                    win_strategy = str(tr["solution_strategy"])

        completion = format_edits_as_patch(edits, reasoning=winning_trace)
        winners_by_task[task_id or prompt] = {
            "task_id": task_id,
            "prompt": prompt,
            "strategy": win_strategy,
            "completion": completion,
        }

        pair_hash = hashlib.sha256(f"{prompt}\0{completion}".encode("utf-8")).hexdigest()
        if pair_hash not in seen_pairs:
            seen_pairs.add(pair_hash)
            sft_rows.append(
                {
                    "task_id": task_id,
                    "strategy_used": rec.get("strategy_used", ""),
                    "solution_strategy": win_strategy,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": completion},
                    ],
                }
            )

    for task_key, winner in winners_by_task.items():
        for loser in losers_by_task.get(task_key, []):
            if loser["completion"] == winner["completion"]:
                continue
            dpo_hash = hashlib.sha256(
                f"{task_key}\0{winner['completion']}\0{loser['completion']}".encode("utf-8")
            ).hexdigest()
            if dpo_hash in seen_dpo:
                continue
            seen_dpo.add(dpo_hash)
            dpo_rows.append(
                {
                    "task_id": winner["task_id"],
                    "chosen_strategy": winner["strategy"],
                    "rejected_strategy": loser["strategy"],
                    "rejected_reason": loser["reason"],
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": winner["prompt"]},
                    ],
                    "chosen": winner["completion"],
                    "rejected": loser["completion"],
                }
            )

    sft_path.write_text(
        "\n".join(json.dumps(r) for r in sft_rows) + ("\n" if sft_rows else ""),
        encoding="utf-8",
    )
    grpo_path.write_text(
        "\n".join(json.dumps(r) for r in grpo_rows) + ("\n" if grpo_rows else ""),
        encoding="utf-8",
    )
    dpo_path.write_text(
        "\n".join(json.dumps(r) for r in dpo_rows) + ("\n" if dpo_rows else ""),
        encoding="utf-8",
    )
    return DatasetBuildSummary(
        raw_records=len(raw_lines),
        deduped_sft_examples=len(sft_rows),
        grpo_prompts=len(grpo_rows),
        sft_path=str(sft_path),
        grpo_path=str(grpo_path),
        dpo_pairs=len(dpo_rows),
        dpo_path=str(dpo_path),
    )


def score_completion_reward(
    completion_text: str,
    workspace_root: Path,
    test_command: list[str] | None = None,
    use_sandbox: bool = True,
    default_targets: list[str] | None = None,
) -> float:
    """Compute dense Stage-5 GRPO reward using format, <10ms static gate, and sandboxed tests."""
    try:
        edits = parse_model_edits(completion_text, workspace_root, default_targets=default_targets)
    except Exception:
        return -1.0
    if not edits:
        return -1.0

    reward = 0.2  # valid structured edit format
    gate = StaticPruningGate().check(workspace_root, edits)
    if not gate.passed:
        return round(reward - 0.5, 4)

    reward += 0.3  # passed AST / scope static gate
    if use_sandbox and test_command:
        outcome = TestRunner(timeout_seconds=10.0).verify(
            workspace_root, edits, command=test_command
        )
        reward += 1.5 * outcome.pass_ratio
        if outcome.regression_count > 0:
            reward -= 0.5
    return round(reward, 4)
