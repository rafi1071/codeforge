"""Tests for CEE-Mini benchmark suite and controlled Retrieval & Routing experiments."""

import unittest

from codeforge.evaluation.experiments import run_retrieval_experiment, run_routing_experiment


class TestBaselineExperiments(unittest.TestCase):
    def test_retrieval_experiment_runs_all_three_strategies(self) -> None:
        metrics = run_retrieval_experiment(token_budget=1200)
        self.assertEqual([m.strategy for m in metrics], ["sequential", "keyword", "structural_graph"])
        by_name = {m.strategy: m for m in metrics}
        self.assertEqual(by_name["structural_graph"].tasks_evaluated, 10)
        self.assertGreaterEqual(
            by_name["structural_graph"].target_file_recall,
            by_name["sequential"].target_file_recall,
        )

    def test_routing_experiment_compares_policies(self) -> None:
        report = run_routing_experiment()
        summaries = {s["label"]: s for s in report["summaries"]}
        self.assertIn("always_strong", summaries)
        self.assertIn("adaptive_bandit", summaries)
        self.assertEqual(summaries["adaptive_bandit"]["tasks_passed"], 10)
        self.assertLess(
            summaries["adaptive_bandit"]["cost_per_successful_task"],
            summaries["always_strong"]["cost_per_successful_task"],
        )


if __name__ == "__main__":
    unittest.main()
