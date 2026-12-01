"""Tests for AdaptiveRouter policies and 3-tier ExperienceMemory."""

import tempfile
import unittest
from pathlib import Path

from codeforge.core.state import EditStrategy, FailureCategory, StrategyTier
from codeforge.intelligence.features import TaskFeatureVector
from codeforge.intelligence.memory import ExperienceMemory
from codeforge.intelligence.router import AdaptiveRouter


class TestRouterAndMemory(unittest.TestCase):
    def test_router_policies_and_online_learning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights_path = Path(tmp) / "weights.json"
            easy_det = TaskFeatureVector(1.0, 1, 0, 1, 200, 0.05, 0.1, 0.05)
            easy_llm = TaskFeatureVector(0.0, 1, 1, 2, 400, 0.25, 0.2, 0.45)
            hard_llm = TaskFeatureVector(0.0, 5, 3, 12, 3200, 0.9, 0.85, 0.8)

            self.assertEqual(AdaptiveRouter("always_strong").route(easy_det).initial_tier, StrategyTier.STRONG_MODEL)
            self.assertEqual(AdaptiveRouter("always_small").route(hard_llm).initial_tier, StrategyTier.SMALL_MODEL)

            rule_router = AdaptiveRouter("rule")
            self.assertEqual(rule_router.route(easy_det).initial_tier, StrategyTier.DETERMINISTIC_TOOL)
            self.assertEqual(rule_router.route(easy_llm).initial_tier, StrategyTier.SMALL_MODEL)
            self.assertEqual(rule_router.route(hard_llm).initial_tier, StrategyTier.STRONG_MODEL)

            bandit = AdaptiveRouter("adaptive_bandit", weights_path=weights_path)
            self.assertEqual(bandit.route(easy_det).initial_tier, StrategyTier.DETERMINISTIC_TOOL)
            bandit.update(easy_llm, StrategyTier.SMALL_MODEL, success=True, cost_usd=0.0001)
            bandit.update_strategy(easy_llm, EditStrategy.DEPENDENCY_PATCH, passed=True, pass_ratio=1.0, regression_count=0)
            bandit.update_strategy(easy_llm, EditStrategy.BROAD_REWRITE, passed=False, pass_ratio=0.0, regression_count=1)
            self.assertTrue(weights_path.exists())

            reloaded = AdaptiveRouter("adaptive_bandit", weights_path=weights_path)
            self.assertGreater(reloaded._counts[StrategyTier.SMALL_MODEL], 1)
            self.assertGreater(reloaded._strategy_counts[EditStrategy.DEPENDENCY_PATCH], 1)
            self.assertEqual(len(reloaded.route(hard_llm).recommended_strategies), 4)

            # Single target file with multiple neighbor context slices should try SMALL_MODEL first under rule policy
            from codeforge.evaluation.benchmark_suite import CEEMiniBenchmark
            from codeforge.core.task_parser import TaskParser
            from codeforge.intelligence.features import TaskFeatureExtractor
            from codeforge.repository.retriever import RepositoryRetriever
            from codeforge.repository.store import RepositoryGraphStore

            bench = CEEMiniBenchmark()
            repo = Path(tmp) / "cee_repo"
            bench.create_workspace(repo)
            t_pag = next(t for t in bench.tasks() if t.spec.task_id == "cee_03_pagination")
            with RepositoryGraphStore(Path(tmp) / "g.db") as st:
                st.index_workspace(repo)
                parsed = TaskParser().parse(t_pag.spec)
                ret = RepositoryRetriever(repo, st).retrieve(parsed, strategy="structural_graph", token_budget=1600)
                feats = TaskFeatureExtractor().extract(parsed, st, ret)
                self.assertEqual(rule_router.route(feats).initial_tier, StrategyTier.SMALL_MODEL)

    def test_experience_memory_three_layers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = ExperienceMemory(Path(tmp) / "mem.db")
            mem.record_episode("t1", "fix_bug", "small_model", FailureCategory.LOGIC, True, 0.0002, 0.4, "Fixed off-by-one")
            mem.promote_verified_strategy("fix_bug", FailureCategory.LOGIC, ["pagination", "offset"], "Use 1-based (page - 1) * page_size")
            mem.promote_verified_strategy("fix_bug", FailureCategory.LOGIC, ["pagination", "offset"], "Use 1-based (page - 1) * page_size")
            mem.set_structural_fact("test_runner", "unittest")

            strategies = mem.retrieve_strategies("fix_bug", FailureCategory.LOGIC)
            self.assertEqual(len(strategies), 1)
            self.assertEqual(strategies[0].verified_successes, 2)
            self.assertEqual(mem.get_structural_facts()["test_runner"], "unittest")
            self.assertEqual(mem.stats()["successful_episodes"], 1)
            mem.close()


if __name__ == "__main__":
    unittest.main()
