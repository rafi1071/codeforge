"""Token-efficient structured prompts favoring surgical search/replace hunks for small models."""

from __future__ import annotations

import difflib

from codeforge.core.state import ParsedTask, PatchCandidate
from codeforge.intelligence.memory import ProceduralStrategy
from codeforge.repository.retriever import RetrievalResult

SYSTEM_PROMPT = (
    "You are CODEFORGE, a precise software engineering synthesizer.\n"
    "Prefer minimal surgical search/replace patches (lowest token cost, zero unrelated edits):\n"
    "<<<REASONING>>>\n<concise root cause & fix plan>\n<<<END_REASONING>>>\n"
    "<<<PATCH: relative/path.py>>>\n"
    "<<<SEARCH>>>\n<exact existing lines to replace>\n"
    "<<<REPLACE>>>\n<updated lines>\n"
    "<<<END_PATCH>>>\n"
    "You may output multiple <<<PATCH>>> blocks. For brand-new files, you may alternatively output valid JSON: "
    '{"reasoning": "...", "edits": [{"path": "...", "new_content": "...", "rationale": "..."}]}.\n'
    "Preserve existing public interfaces unless asked, and ensure valid Python syntax."
)


def build_initial_prompt(
    parsed: ParsedTask,
    retrieval: RetrievalResult,
    procedural_hints: list[ProceduralStrategy] | None = None,
    repo_map: str = "",
) -> str:
    """Construct compact initial prompt grounded in structural repository slices and repo map."""
    parts = [f"TASK ({parsed.intent}): {parsed.spec.description}"]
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
    if repo_map:
        parts.append(repo_map)

    parts.append(
        f"RETRIEVED CONTEXT ({retrieval.strategy}, {retrieval.total_tokens} est tokens):\n"
        f"{retrieval.format_context()}"
    )
    return "\n\n".join(parts)


def build_repair_prompt(
    parsed: ParsedTask,
    prior: PatchCandidate,
    failure_category: str,
    localized_error: str,
    retrieval: RetrievalResult,
    procedural_hints: list[ProceduralStrategy] | None = None,
) -> str:
    """Construct compact repair prompt carrying localized traceback and concise diff/context."""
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

    if prior.edits:
        prior_blocks = []
        orig_by_path = {sl.path: sl.content for sl in retrieval.slices}
        for e in prior.edits:
            lines = e.new_content.splitlines()
            if len(lines) <= 90 or e.path not in orig_by_path:
                prior_blocks.append(f"# PRIOR CANDIDATE FILE: {e.path}\n{e.new_content}")
            else:
                diff = "\n".join(
                    difflib.unified_diff(
                        orig_by_path[e.path].splitlines(),
                        lines,
                        fromfile=f"a/{e.path}",
                        tofile=f"b/{e.path}",
                        n=3,
                        lineterm="",
                    )
                )
                prior_blocks.append(diff or f"# PRIOR CANDIDATE FILE: {e.path}\n{e.new_content}")
        parts.append("\n\n".join(prior_blocks))
    else:
        parts.append(retrieval.format_context())

    return "\n\n".join(parts)
