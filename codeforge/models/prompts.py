"""Token-efficient structured prompts favoring surgical search/replace hunks for small models."""

from __future__ import annotations

import difflib

from codeforge.core.state import ParsedTask, PatchCandidate
from codeforge.intelligence.memory import ProceduralStrategy
from codeforge.repository.retriever import RetrievalResult

SYSTEM_PROMPT = (
    "You are CODEFORGE, a precise software engineering synthesizer.\n"
    "Output changes using EITHER:\n"
    "1) Surgical search/replace patches (for editing existing files):\n"
    "<<<PATCH: relative/path>>>\n"
    "<<<SEARCH>>>\n<exact existing lines>\n<<<REPLACE>>>\n<fixed lines>\n<<<END_PATCH>>>\n"
    "2) Full-file blocks (for creating new files such as HTML/CSS/JS/Python or full rewrites):\n"
    "<<<FILE: relative/path>>>\n"
    "<complete file contents>\n"
    "<<<END_FILE>>>\n"
    "Always specify the exact relative/path in <<<PATCH: ...>>> or <<<FILE: ...>>>. "
    "You may emit multiple blocks across multiple files.\n"
    "Keep changes clean, complete, and syntactically valid."
)

STRATEGY_DIRECTIVES = {
    "surgical_single_fn": "Modify only the defective function/method cleanly; preserve existing callers and signatures.",
    "dependency_patch": "Check callers/imports across listed dependencies and update all interacting sites consistently.",
    "expand_context_first": "Inspect cross-module interfaces; if a needed dependency file is omitted, emit <<<NEED_CONTEXT: relative/path.py>>>.",
    "broad_rewrite": "Refactor the full target block/module cleanly when isolated tweaks leave invariants broken.",
}


_WEB_DESIGN_SPEC = (
    "WEB DESIGN QUALITY SPEC:\n"
    "- Define a cohesive CSS custom property palette in :root (dark default: #0b0f17 bg, #131a26 surface, #1c2536 surface-2, #f1f5f9 text, #94a3b8 muted, #3b82f6/#22d3ee accent) "
    "and override all of those same variables cleanly in body.light-theme / [data-theme='light'].\n"
    "- Include *, *::before, *::after { box-sizing: border-box; } and img, svg, canvas { max-width: 100%; height: auto; } (zero horizontal overflow).\n"
    "- Explicitly set BOTH `color` and `background` on EVERY button, .btn, .chip, and .filter-btn (>=4.5:1 WCAG contrast in both dark and light modes; never leave unstyled white buttons or dark text on dark buttons).\n"
    "- Use clean responsive CSS Grid/Flexbox, subtle 1px borders, distinct inline <svg> icons, and real interactive JS state."
)


def _is_web_task(parsed: ParsedTask, retrieval: RetrievalResult) -> bool:
    desc = parsed.spec.description.lower()
    if any(k in desc for k in ("website", "web app", "html", "css", "landing page", "dashboard")):
        return True
    all_paths = list(parsed.spec.target_files) + [sl.path for sl in retrieval.slices]
    return any(p.endswith((".html", ".htm", ".css")) for p in all_paths)


def build_initial_prompt(
    parsed: ParsedTask,
    retrieval: RetrievalResult,
    procedural_hints: list[ProceduralStrategy] | None = None,
    repo_map: str = "",
    solution_strategy: str = "",
    solution_plan: str = "",
) -> str:
    """Construct compact initial prompt grounded in structural repository slices and plan."""
    parts = [f"TASK ({parsed.intent}): {parsed.spec.description}"]
    if solution_strategy:
        directive = STRATEGY_DIRECTIVES.get(solution_strategy, "")
        parts.append(f"STRATEGY ({solution_strategy}): {directive}" if directive else f"STRATEGY: {solution_strategy}")
    if solution_plan:
        parts.append(solution_plan)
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
    if _is_web_task(parsed, retrieval):
        parts.append(_WEB_DESIGN_SPEC)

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
    solution_strategy: str = "",
) -> str:
    """Construct compact repair prompt carrying localized traceback and concise diff/context."""
    strat_tag = f", strategy={solution_strategy}" if solution_strategy else ""
    parts = [
        f"TASK ({parsed.intent}): {parsed.spec.description}",
        f"REPAIR NEEDED (prior tier={prior.tier.value}{strat_tag}, failure_class={failure_category}):\n{localized_error}",
    ]
    if solution_strategy and solution_strategy in STRATEGY_DIRECTIVES:
        parts.append(f"NEXT STRATEGY ({solution_strategy}): {STRATEGY_DIRECTIVES[solution_strategy]}")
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
        if "+expanded" in retrieval.strategy:
            edited_paths = {e.path for e in prior.edits}
            extra_blocks = [
                f"# EXPANDED CONTEXT FILE: {sl.path} (reason={sl.reason})\n{sl.content}"
                for sl in retrieval.slices
                if sl.path not in edited_paths and sl.reason.startswith(("requested_", "expanded_"))
            ]
            if extra_blocks:
                parts.append("\n\n".join(extra_blocks))
    else:
        parts.append(
            "FORMAT REMINDER: Your previous response produced 0 parsed edits. "
            "Wrap every change in:\n"
            "<<<PATCH: relative/path.py>>>\n<<<SEARCH>>>\n<exact lines>\n<<<REPLACE>>>\n<fixed lines>\n<<<END_PATCH>>>"
        )
        parts.append(retrieval.format_context())

    return "\n\n".join(parts)
