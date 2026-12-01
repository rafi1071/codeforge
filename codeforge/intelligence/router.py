"""Adaptive reasoning router: baseline fixed policies, rule policy, and learned contextual bandit."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from codeforge.core.state import EditStrategy, StrategyTier
from codeforge.intelligence.features import TaskFeatureVector

TIER_ORDER: tuple[StrategyTier, ...] = (
    StrategyTier.DETERMINISTIC_TOOL,
    StrategyTier.SMALL_MODEL,
    StrategyTier.MEDIUM_MODEL,
    StrategyTier.STRONG_MODEL,
)

EDIT_STRATEGY_ORDER: tuple[EditStrategy, ...] = (
    EditStrategy.SURGICAL_SINGLE_FN,
    EditStrategy.DEPENDENCY_PATCH,
    EditStrategy.EXPAND_CONTEXT_FIRST,
    EditStrategy.BROAD_REWRITE,
)

# Relative per-call cost weights reflecting ~10x-20x spread from small to strong models
TIER_COST_PENALTY: dict[StrategyTier, float] = {
    StrategyTier.DETERMINISTIC_TOOL: 0.00,
    StrategyTier.SMALL_MODEL: 0.05,
    StrategyTier.MEDIUM_MODEL: 0.18,
    StrategyTier.STRONG_MODEL: 0.55,
}


@dataclass(frozen=True)
class RoutingDecision:
    """Selected initial tier, escalation ladder, strategy ranking, and explanation."""

    initial_tier: StrategyTier
    escalation_ladder: list[StrategyTier]
    policy_name: str
    reason: str
    predicted_scores: dict[str, float] = field(default_factory=dict)
    recommended_strategies: list[EditStrategy] = field(
        default_factory=lambda: list(EDIT_STRATEGY_ORDER)
    )


class AdaptiveRouter:
    """Selects the cheapest adequate reasoning tier and learns online from verified outcomes."""

    def __init__(
        self,
        policy: str = "adaptive_bandit",
        weights_path: Path | None = None,
        exploration_alpha: float = 0.25,
    ) -> None:
        self.policy = policy
        self.weights_path = weights_path
        self.exploration_alpha = exploration_alpha
        self.feature_dim = 9
        self._weights: dict[StrategyTier, list[float]] = self._default_weights()
        self._counts: dict[StrategyTier, int] = {tier: 1 for tier in TIER_ORDER}
        self._strategy_weights: dict[EditStrategy, list[float]] = self._default_strategy_weights()
        self._strategy_counts: dict[EditStrategy, int] = {st: 1 for st in EDIT_STRATEGY_ORDER}
        if self.weights_path and self.weights_path.exists():
            self._load()

    @staticmethod
    def _default_weights() -> dict[StrategyTier, list[float]]:
        # Feature order: [bias, is_det, files, depth, complexity, tokens, uncertainty, risk, intent_diff]
        return {
            StrategyTier.DETERMINISTIC_TOOL: [-1.5, 4.0, 0.0, 0.0, 0.0, 0.0, -1.5, -1.0, -1.0],
            StrategyTier.SMALL_MODEL:        [0.95, -0.5, -0.35, -0.30, -0.30, -0.25, -0.55, -0.45, -0.45],
            StrategyTier.MEDIUM_MODEL:       [0.55, -1.0, 0.25, 0.25, 0.20, 0.15, 0.25, 0.20, 0.25],
            StrategyTier.STRONG_MODEL:       [0.10, -2.0, 0.55, 0.45, 0.45, 0.35, 0.65, 0.60, 0.55],
        }

    @staticmethod
    def _default_strategy_weights() -> dict[EditStrategy, list[float]]:
        return {
            EditStrategy.SURGICAL_SINGLE_FN:   [1.25, 0.20, -0.15, -0.25, -0.15, -0.10, -0.15, -0.20, -0.15],
            EditStrategy.DEPENDENCY_PATCH:     [0.55, -0.20, 0.25, 0.35, 0.20, 0.15, 0.20, 0.25, 0.20],
            EditStrategy.EXPAND_CONTEXT_FIRST: [0.15, -0.30, 0.20, 0.40, 0.25, -0.35, 0.40, 0.25, 0.20],
            EditStrategy.BROAD_REWRITE:        [0.05, -0.80, 0.15, 0.10, 0.35, 0.10, 0.20, 0.20, 0.30],
        }

    def select_strategy_order(self, features: TaskFeatureVector) -> list[EditStrategy]:
        """Rank engineering edit strategies by contextual UCB score."""
        vec = features.as_vector()
        total_n = sum(self._strategy_counts.values())
        scored: list[tuple[float, EditStrategy]] = []
        for st in EDIT_STRATEGY_ORDER:
            mean = self._dot(self._strategy_weights[st], vec)
            ucb = self.exploration_alpha * math.sqrt(math.log(total_n + 1.0) / self._strategy_counts[st])
            scored.append((mean + ucb, st))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [st for _, st in scored]

    def route(self, features: TaskFeatureVector, allow_escalation: bool = True) -> RoutingDecision:
        """Choose the initial tier, strategy order, and escalation path under policy."""
        strategy_order = self.select_strategy_order(features)
        if self.policy == "always_strong":
            return RoutingDecision(
                initial_tier=StrategyTier.STRONG_MODEL,
                escalation_ladder=[StrategyTier.STRONG_MODEL],
                policy_name="always_strong",
                reason="Fixed strongest-model baseline",
                recommended_strategies=strategy_order,
            )

        if self.policy == "always_small":
            return RoutingDecision(
                initial_tier=StrategyTier.SMALL_MODEL,
                escalation_ladder=[StrategyTier.SMALL_MODEL],
                policy_name="always_small",
                reason="Fixed smallest-model baseline",
                recommended_strategies=strategy_order,
            )

        if self.policy == "small_with_tools":
            ladder = (
                [StrategyTier.DETERMINISTIC_TOOL, StrategyTier.SMALL_MODEL]
                if features.is_deterministic >= 0.5
                else [StrategyTier.SMALL_MODEL]
            )
            return RoutingDecision(
                initial_tier=ladder[0],
                escalation_ladder=ladder,
                policy_name="small_with_tools",
                reason="Deterministic AST tools + smallest model tier",
                recommended_strategies=strategy_order,
            )

        if self.policy == "rule":
            tier = self._rule_select(features)
            ladder = self._build_ladder(tier, allow_escalation)
            return RoutingDecision(
                initial_tier=tier,
                escalation_ladder=ladder,
                policy_name="rule",
                reason=f"Rule thresholds (det={features.is_deterministic}, unc={features.uncertainty}, risk={features.change_risk})",
                recommended_strategies=strategy_order,
            )

        if self.policy == "adaptive_bandit":
            return self._bandit_select(features, allow_escalation, strategy_order)

        raise ValueError(f"Unknown routing policy: {self.policy!r}")

    def _ucb_update(
        self,
        weights: dict,
        counts: dict,
        key: object,
        vec: list[float],
        reward: float,
    ) -> None:
        w = weights[key]
        pred = self._dot(w, vec)
        err = reward - pred
        lr = 0.12 / math.sqrt(counts[key])
        for i in range(self.feature_dim):
            w[i] = max(-5.0, min(5.0, w[i] + lr * err * vec[i]))
        counts[key] += 1
        if self.weights_path:
            self._save()

    def update(self, features: TaskFeatureVector, tier: StrategyTier, success: bool, cost_usd: float) -> None:
        """Online policy update using verified execution outcome and cost penalty."""
        vec = features.as_vector()
        reward = (1.0 if success else -0.4) - min(0.5, cost_usd * 20.0) - TIER_COST_PENALTY[tier] * 0.5
        self._ucb_update(self._weights, self._counts, tier, vec, reward)

    def update_strategy(
        self,
        features: TaskFeatureVector,
        strategy: EditStrategy,
        passed: bool,
        pass_ratio: float,
        regression_count: int,
    ) -> None:
        """Update strategy RL weights: +1.0 clean pass, -0.5 regression, -1.0..0.5 failure."""
        if passed and regression_count == 0:
            reward = 1.0
        elif regression_count > 0:
            reward = -0.5
        else:
            reward = -1.0 + 0.5 * max(0.0, min(1.0, pass_ratio))
        self._ucb_update(self._strategy_weights, self._strategy_counts, strategy, features.as_vector(), reward)

    def _rule_select(self, f: TaskFeatureVector) -> StrategyTier:
        if f.is_deterministic >= 0.5:
            return StrategyTier.DETERMINISTIC_TOOL
        if f.uncertainty <= 0.50 and f.change_risk <= 0.50 and f.files_involved <= 2:
            return StrategyTier.SMALL_MODEL
        if f.uncertainty < 0.72 and f.change_risk < 0.72:
            return StrategyTier.MEDIUM_MODEL
        return StrategyTier.STRONG_MODEL

    def _bandit_select(
        self,
        f: TaskFeatureVector,
        allow_escalation: bool,
        strategy_order: list[EditStrategy] | None = None,
    ) -> RoutingDecision:
        strategies = strategy_order or self.select_strategy_order(f)
        if f.is_deterministic >= 0.5:
            tier = StrategyTier.DETERMINISTIC_TOOL
            ladder = [StrategyTier.DETERMINISTIC_TOOL, StrategyTier.SMALL_MODEL, StrategyTier.STRONG_MODEL] if allow_escalation else [tier]
            return RoutingDecision(
                initial_tier=tier,
                escalation_ladder=ladder,
                policy_name="adaptive_bandit",
                reason="Deterministic AST tool eligible (zero-token tier)",
                predicted_scores={tier.value: 1.0},
                recommended_strategies=strategies,
            )

        vec = f.as_vector()
        total_n = sum(self._counts.values())
        scores: dict[str, float] = {}
        best_tier = StrategyTier.SMALL_MODEL
        best_score = -1e9

        for tier in (StrategyTier.SMALL_MODEL, StrategyTier.MEDIUM_MODEL, StrategyTier.STRONG_MODEL):
            mean = self._dot(self._weights[tier], vec) - TIER_COST_PENALTY[tier]
            ucb = self.exploration_alpha * math.sqrt(math.log(total_n + 1.0) / self._counts[tier])
            score = mean + ucb
            scores[tier.value] = round(score, 4)
            if score > best_score:
                best_score = score
                best_tier = tier

        ladder = self._build_ladder(best_tier, allow_escalation)
        return RoutingDecision(
            initial_tier=best_tier,
            escalation_ladder=ladder,
            policy_name="adaptive_bandit",
            reason=f"Contextual UCB utility scores={scores}",
            predicted_scores=scores,
            recommended_strategies=strategies,
        )

    @staticmethod
    def _build_ladder(start: StrategyTier, allow_escalation: bool) -> list[StrategyTier]:
        if not allow_escalation:
            return [start]
        idx = TIER_ORDER.index(start)
        return list(TIER_ORDER[idx:])

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def _save(self) -> None:
        assert self.weights_path is not None
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "weights": {t.value: self._weights[t] for t in TIER_ORDER},
            "counts": {t.value: self._counts[t] for t in TIER_ORDER},
            "strategy_weights": {s.value: self._strategy_weights[s] for s in EDIT_STRATEGY_ORDER},
            "strategy_counts": {s.value: self._strategy_counts[s] for s in EDIT_STRATEGY_ORDER},
        }
        self.weights_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load(self) -> None:
        assert self.weights_path is not None
        try:
            payload = json.loads(self.weights_path.read_text(encoding="utf-8"))
            self._load_arm_dict(payload.get("weights", {}), payload.get("counts", {}), TIER_ORDER, self._weights, self._counts)
            self._load_arm_dict(
                payload.get("strategy_weights", {}),
                payload.get("strategy_counts", {}),
                EDIT_STRATEGY_ORDER,
                self._strategy_weights,
                self._strategy_counts,
            )
        except Exception:
            pass

    @staticmethod
    def _load_arm_dict(raw_w: dict, raw_c: dict, keys: tuple, dst_w: dict, dst_c: dict) -> None:
        for k in keys:
            if k.value in raw_w:
                dst_w[k] = [float(x) for x in raw_w[k.value]]
            if k.value in raw_c:
                dst_c[k] = max(1, int(raw_c[k.value]))
