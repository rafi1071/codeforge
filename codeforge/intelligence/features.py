"""Measurable task and repository feature extraction for adaptive routing."""

from __future__ import annotations

from dataclasses import dataclass

from codeforge.core.state import ParsedTask
from codeforge.repository.retriever import RetrievalResult
from codeforge.repository.store import RepositoryGraphStore


@dataclass(frozen=True)
class TaskFeatureVector:
    """Normalized structural and uncertainty features guiding strategy selection."""

    is_deterministic: float
    files_involved: int
    dependency_depth: int
    max_complexity: int
    context_tokens: int
    uncertainty: float
    change_risk: float
    intent_difficulty: float

    def as_vector(self) -> list[float]:
        """Return bounded [0, 1] feature vector with bias term for online bandit policy."""
        return [
            1.0,
            self.is_deterministic,
            min(1.0, self.files_involved / 6.0),
            min(1.0, self.dependency_depth / 3.0),
            min(1.0, self.max_complexity / 15.0),
            min(1.0, self.context_tokens / 4000.0),
            min(1.0, max(0.0, self.uncertainty)),
            min(1.0, max(0.0, self.change_risk)),
            min(1.0, max(0.0, self.intent_difficulty)),
        ]


class TaskFeatureExtractor:
    """Computes task difficulty features from parsed cues, AST complexity, and graph retrieval."""

    _INTENT_PRIOR = {
        "rename_symbol": 0.05,
        "remove_unused_imports": 0.05,
        "fix_bug": 0.45,
        "implement_feature": 0.55,
        "refactor": 0.65,
        "optimize": 0.75,
        "security": 0.80,
    }

    def extract(
        self,
        parsed: ParsedTask,
        store: RepositoryGraphStore,
        retrieval: RetrievalResult,
    ) -> TaskFeatureVector:
        """Compute measurable features without calling any LLM."""
        files_involved = (
            len(parsed.spec.target_files)
            if parsed.spec.target_files
            else min(3, max(1, len(retrieval.slices)))
        )
        max_complexity = 1
        for sl in retrieval.slices:
            for sym in store.get_file_symbols(sl.path):
                max_complexity = max(max_complexity, int(sym["complexity"]))

        # Empirical adjustment: deeper dependencies or complex AST functions raise uncertainty
        adj_uncertainty = parsed.estimated_uncertainty
        if retrieval.dependency_depth >= 2 and not parsed.spec.target_files:
            adj_uncertainty = min(0.95, adj_uncertainty + 0.12)
        if max_complexity >= 8:
            adj_uncertainty = min(0.95, adj_uncertainty + 0.10)

        adj_risk = parsed.estimated_risk
        if files_involved >= 3:
            adj_risk = min(0.95, adj_risk + 0.15)

        return TaskFeatureVector(
            is_deterministic=1.0 if parsed.is_deterministic_eligible else 0.0,
            files_involved=files_involved,
            dependency_depth=retrieval.dependency_depth,
            max_complexity=max_complexity,
            context_tokens=retrieval.total_tokens,
            uncertainty=round(adj_uncertainty, 3),
            change_risk=round(adj_risk, 3),
            intent_difficulty=self._INTENT_PRIOR.get(parsed.intent, 0.5),
        )
