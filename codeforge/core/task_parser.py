"""Task understanding engine: intent extraction, deterministic tool matching, and cues."""

from __future__ import annotations

import re
from typing import Any

from codeforge.core.state import ParsedTask, TaskSpec

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "when", "where",
        "what", "which", "should", "must", "need", "make", "code", "file", "files",
        "function", "class", "method", "module", "using", "across", "ensure", "handle",
        "return", "returns", "value", "values", "only", "also", "have", "does", "not",
    }
)

_RENAME_RE = re.compile(
    r"\brename\s+(?:the\s+)?(?:symbol|function|method|class|variable|identifier)?\s*"
    r"[`'\"]?([A-Za-z_][A-Za-z0-9_]*)[`'\"]?\s+(?:to|->|into)\s+"
    r"[`'\"]?([A-Za-z_][A-Za-z0-9_]*)[`'\"]?",
    re.IGNORECASE,
)

_REMOVE_UNUSED_IMPORTS_RE = re.compile(
    r"\b(?:remove|clean(?:\s+up)?|delete|prune)\s+(?:all\s+)?unused\s+imports\b",
    re.IGNORECASE,
)


class TaskParser:
    """Extracts intent, symbol hints, keywords, and deterministic eligibility."""

    def parse(self, spec: TaskSpec) -> ParsedTask:
        """Analyze a TaskSpec into structured cues for routing and retrieval."""
        text = spec.description.strip()
        det_action = self._detect_deterministic_action(text, spec.target_files)
        intent = self._classify_intent(text, det_action)
        symbol_hints = self._extract_symbol_hints(text, det_action)
        keywords = self._extract_keywords(text, symbol_hints)
        uncertainty, risk = self._estimate_priors(text, intent, det_action, spec.target_files)

        return ParsedTask(
            spec=spec,
            intent=intent,
            keywords=keywords,
            symbol_hints=symbol_hints,
            is_deterministic_eligible=det_action is not None,
            deterministic_action=det_action,
            estimated_uncertainty=uncertainty,
            estimated_risk=risk,
        )

    def _detect_deterministic_action(
        self, text: str, target_files: list[str]
    ) -> dict[str, Any] | None:
        # Pure renames with explicit old->new names are deterministically solvable unless multi-step prose follows
        m_rename = _RENAME_RE.search(text)
        if m_rename and len(text.split()) <= 20 and " and " not in text.lower():
            return {
                "action": "rename_symbol",
                "old_name": m_rename.group(1),
                "new_name": m_rename.group(2),
                "target_files": list(target_files),
            }

        if _REMOVE_UNUSED_IMPORTS_RE.search(text) and len(text.split()) <= 20:
            return {
                "action": "remove_unused_imports",
                "target_files": list(target_files),
            }
        return None

    def _classify_intent(self, text: str, det_action: dict[str, Any] | None) -> str:
        if det_action:
            return str(det_action["action"])
        lower = text.lower()
        rules = [
            ("security", ("sql injection", "xss", "sanitize", "secret", "auth", "token", "escape", "unsafe", "security")),
            ("optimize", ("optimize", "performance", "faster", "o(n", "complexity", "cache", "latency", "memory")),
            ("fix_bug", ("fix", "bug", "error", "failing", "exception", "crash", "broken", "wrong", "regression")),
            ("refactor", ("refactor", "extract", "split", "clean", "rename", "restructure", "simplify")),
            ("implement_feature", ("implement", "add", "create", "build", "support", "endpoint", "feature")),
        ]
        for intent, cues in rules:
            if any(cue in lower for cue in cues):
                return intent
        return "implement_feature"

    def _extract_symbol_hints(self, text: str, det_action: dict[str, Any] | None) -> list[str]:
        hints: list[str] = []
        if det_action:
            for key in ("old_name", "new_name"):
                if key in det_action:
                    hints.append(str(det_action[key]))

        # Backticked / quoted identifiers, snake_case, CamelCase, file names
        for pat in (
            r"[`'\"]([A-Za-z_][A-Za-z0-9_\.]*)[`'\"]",
            r"\b([a-z]+_[a-z0-9_]+)\b",
            r"\b([A-Z][a-zA-Z0-9]+[A-Z][a-zA-Z0-9]*)\b",
            r"\b([A-Za-z0-9_/\-]+\.py)\b",
        ):
            for match in re.findall(pat, text):
                if match not in hints:
                    hints.append(match)
        return hints[:20]

    def _extract_keywords(self, text: str, symbol_hints: list[str]) -> list[str]:
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text)
        seen: set[str] = set()
        result: list[str] = []
        for sym in symbol_hints:
            for part in re.split(r"[._/\\\-]+", sym):
                low = part.lower()
                if len(low) >= 2 and low not in _STOPWORDS and low not in seen:
                    seen.add(low)
                    result.append(low)
        for tok in tokens:
            low = tok.lower()
            if low not in _STOPWORDS and low not in seen:
                seen.add(low)
                result.append(low)
        return result[:24]

    def _estimate_priors(
        self,
        text: str,
        intent: str,
        det_action: dict[str, Any] | None,
        target_files: list[str],
    ) -> tuple[float, float]:
        if det_action is not None:
            return 0.05, 0.15

        lower = text.lower()
        uncertainty = 0.35
        risk = 0.30

        if intent in ("security", "optimize"):
            uncertainty += 0.20
            risk += 0.25
        elif intent == "refactor":
            uncertainty += 0.15
            risk += 0.20
        elif intent == "fix_bug":
            uncertainty += 0.10
            risk += 0.15

        if any(w in lower for w in ("concurrency", "async", "thread", "race", "migration", "schema", "across")):
            uncertainty += 0.20
            risk += 0.20
        if len(target_files) > 2:
            uncertainty += 0.10
            risk += 0.15
        if len(text.split()) > 35:
            uncertainty += 0.10

        return min(0.95, round(uncertainty, 3)), min(0.95, round(risk, 3))
