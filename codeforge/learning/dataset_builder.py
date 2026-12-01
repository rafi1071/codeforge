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
    """Convert raw verified trajectories.jsonl into deduplicated SFT and GRPO datasets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sft_path = output_dir / "sft_train.jsonl"
    grpo_path = output_dir / "grpo_prompts.jsonl"

    raw_lines = (
        [ln for ln in trajectories_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if trajectories_jsonl.exists()
        else []
    )

    seen_pairs: set[str] = set()
    seen_prompts: set[str] = set()
    sft_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []

    for line in raw_lines:
        rec = json.loads(line)
        if not rec.get("success") or not rec.get("verified_edits"):
            continue
        prompt = str(rec.get("prompt", "")).strip()
        edits = list(rec["verified_edits"])
        if not prompt or not edits:
            continue

        # Pick winning reasoning trace from the last passing candidate if present
        winning_trace = ""
        for tr in rec.get("candidate_traces", []):
            if tr.get("exec_passed") and tr.get("reasoning_trace"):
                winning_trace = str(tr["reasoning_trace"])

        completion = format_edits_as_patch(edits, reasoning=winning_trace)
        pair_hash = hashlib.sha256(f"{prompt}\0{completion}".encode("utf-8")).hexdigest()
        if pair_hash not in seen_pairs:
            seen_pairs.add(pair_hash)
            sft_rows.append(
                {
                    "task_id": rec.get("task_id", ""),
                    "strategy_used": rec.get("strategy_used", ""),
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": completion},
                    ],
                }
            )

        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if prompt_hash not in seen_prompts:
            seen_prompts.add(prompt_hash)
            grpo_rows.append(
                {
                    "task_id": rec.get("task_id", ""),
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "expected_files": [str(e["path"]) for e in edits],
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
    return DatasetBuildSummary(
        raw_records=len(raw_lines),
        deduped_sft_examples=len(sft_rows),
        grpo_prompts=len(grpo_rows),
        sft_path=str(sft_path),
        grpo_path=str(grpo_path),
    )


def score_completion_reward(
    completion_text: str,
    workspace_root: Path,
    test_command: list[str] | None = None,
    use_sandbox: bool = True,
) -> float:
    """Compute dense Stage-5 GRPO reward using format, <10ms static gate, and sandboxed tests."""
    try:
        edits = parse_model_edits(completion_text, workspace_root)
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
