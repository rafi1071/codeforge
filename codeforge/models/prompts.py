"""Token-efficient structured prompts for initial synthesis and execution-guided repair."""

from __future__ import annotations

from codeforge.core.state import ParsedTask, PatchCandidate
from codeforge.intelligence.memory import ProceduralStrategy
from codeforge.repository.retriever import RetrievalResult

SYSTEM_PROMPT = (
    "You are CODEFORGE, a precise software engineering synthesizer. "
    "Return ONLY valid JSON matching:\n"
    '{"reasoning": "<concise root cause & plan>", '
    '"edits": [{"path": "<relative/path.py>", "new_content": "<full updated file content>", "rationale": "<why>"}]}\n'
    "Preserve existing public interfaces unless asked, keep changes minimal, and ensure clean Python syntax."
)


def build_initial_prompt(
    parsed: ParsedTask,
    retrieval: RetrievalResult,
    procedural_hints: list[ProceduralStrategy] | None = None,
) -> str:
    """Construct compact initial prompt grounded in structural repository slices."""
    parts = [
        f"TASK ({parsed.intent}): {parsed.spec.description}",
    ]
    if parsed.spec.acceptance_criteria:
        parts.append("ACCEPTANCE CRITERIA:\n- " + "\n- ".join(parsed.spec.acceptance_criteria))
    if parsed.spec.target_files:
        parts.append("TARGET FILES: " + ", ".join(parsed.spec.target_files))
    if procedural_hints:
        hints = "\n".join(
            f"- [{h.failure_category} x{h.verified_successes}] {h.guidance}"
            for h in procedural_hints
        )
        parts.append(f"VERIFIED PRIOR STRATEGIES:\n{hints}")

    parts.append(f"RETRIEVED CONTEXT ({retrieval.strategy}, {retrieval.total_tokens} est tokens):\n{retrieval.format_context()}")
    return "\n\n".join(parts)


def build_repair_prompt(
    parsed: ParsedTask,
    prior: PatchCandidate,
    failure_category: str,
    localized_error: str,
    retrieval: RetrievalResult,
    procedural_hints: list[ProceduralStrategy] | None = None,
) -> str:
    """Construct compact repair prompt carrying localized traceback and surprise feedback."""
    prior_files = "\n\n".join(
        f"# PRIOR CANDIDATE FILE: {e.path}\n{e.new_content}" for e in prior.edits
    )
    parts = [
        f"TASK ({parsed.intent}): {parsed.spec.description}",
        f"REPAIR NEEDED (prior tier={prior.tier.value}, failure_class={failure_category}):\n{localized_error}",
    ]
    if procedural_hints:
        hints = "\n".join(
            f"- [{h.failure_category} x{h.verified_successes}] {h.guidance}"
            for h in procedural_hints
        )
        parts.append(f"VERIFIED REPAIR GUIDANCE:\n{hints}")
    parts.append(prior_files or retrieval.format_context())
    return "\n\n".join(parts)
