"""Tests for resilient surgical patching, CEE-Pro 43-file benchmark, 4-way ablation, and Engine SDK/HTTP API."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from codeforge.config import CodeforgeConfig
from codeforge.core.orchestrator import Orchestrator
from codeforge.core.state import StrategyTier, TaskSpec
from codeforge.engine import CodeforgeEngine
from codeforge.evaluation.ablation import run_four_way_ablation
from codeforge.evaluation.cee_pro import CEEProBenchmark
from codeforge.evaluation.experiments import run_retrieval_experiment
from codeforge.execution.patcher import parse_model_edits
from codeforge.models.adapters import ScriptedModelAdapter, TieredModelRegistry
from codeforge.models.base import ModelRequest
from codeforge.config import DEFAULT_TIERS
from codeforge.server import handle_api_request


class TestSurgicalEngineAndAblation(unittest.TestCase):
    def test_resilient_surgical_patch_handles_whitespace_and_multiple_hunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text(
                "def foo(x):\n    return x + 1\n\ndef bar(y):\n    return y * 2\n",
                encoding="utf-8",
            )
            raw = (
                "<<<REASONING>>>\nFix foo and bar\n<<<END_REASONING>>>\n"
                "<<<PATCH: app.py>>>\n"
                "<<<SEARCH>>>\n"
                "return x + 1   \r\n"
                "<<<REPLACE>>>\n"
                "return x + 10\r\n"
                "<<<END_PATCH>>>\n"
                "<<<PATCH: app.py>>>\n"
                "<<<SEARCH>>>\n"
                "    return y * 2\n"
                "<<<REPLACE>>>\n"
                "    return y * 3\n"
                "<<<END_PATCH>>>"
            )
            edits = parse_model_edits(raw, root)
            self.assertEqual(len(edits), 1)
            self.assertIn("return x + 10", edits[0].new_content)
            self.assertIn("return y * 3", edits[0].new_content)

            json_sr = json.dumps({
                "reasoning": "json search/replace",
                "edits": [{"path": "app.py", "search": "return x + 1", "replace": "return x + 99"}],
            })
            edits2 = parse_model_edits(json_sr, root)
            self.assertIn("return x + 99", edits2[0].new_content)

            # Markdown fenced single-function splice preserves bar() untouched
            md_raw = "Here is the fixed foo:\n```python\ndef foo(x):\n    return x + 42\n```\n"
            edits3 = parse_model_edits(md_raw, root, default_targets=["app.py"])
            self.assertEqual(len(edits3), 1)
            self.assertIn("return x + 42", edits3[0].new_content)
            self.assertIn("def bar(y):", edits3[0].new_content)

    def test_unittest_normalization_and_shared_tier_dedup(self) -> None:
        from codeforge.execution.test_runner import TestRunner

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tests").mkdir()
            norm = TestRunner._normalize_command(root, [sys.executable, "-m", "unittest", "tests/test_mod.py", "-v"])
            self.assertEqual(norm, [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "tests", "-p", "test_mod.py", "-v"])

            # Shared adapter between medium and strong tiers should not run redundant repair loops twice
            (root / "m.py").write_text("def f():\n    return 1\n", encoding="utf-8")
            (root / "tests" / "test_m.py").write_text(
                "import unittest\nfrom m import f\nclass T(unittest.TestCase):\n"
                "    def test_f(self): self.assertEqual(f(), 2)\n",
                encoding="utf-8",
            )
            shared = ScriptedModelAdapter(
                DEFAULT_TIERS["medium_model"],
                lambda r: json.dumps({"edits": [{"path": "m.py", "new_content": f"def f():\n    return {10 + r.attempt}\n"}]}),
            )
            reg = TieredModelRegistry({
                StrategyTier.MEDIUM_MODEL: shared,
                StrategyTier.STRONG_MODEL: shared,
            })
            cfg = CodeforgeConfig(
                workspace_root=root,
                routing_policy="rule",
                max_repair_iterations=2,
                beam_width=1,
                enable_adversarial_tests=False,
            )
            with Orchestrator(cfg, registry=reg) as orch:
                res = orch.solve(
                    TaskSpec(task_id="dedup-tier", description="Fix complex async race in m.py", target_files=["m.py"], test_command=[sys.executable, "-m", "unittest", "tests/test_m.py"])
                )
            self.assertFalse(res.success)
            self.assertEqual(res.model_calls, 2)

    def test_duplicate_candidate_skipping_and_disabled_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tests").mkdir()
            (root / "m.py").write_text("def f():\n    return 1\n", encoding="utf-8")
            (root / "tests" / "test_m.py").write_text(
                "import unittest\nfrom m import f\nclass T(unittest.TestCase):\n"
                "    def test_f(self): self.assertEqual(f(), 2)\n",
                encoding="utf-8",
            )
            bad = json.dumps({"edits": [{"path": "m.py", "new_content": "def f():\n    return 1\n"}]})
            reg = TieredModelRegistry({
                StrategyTier.SMALL_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["small_model"], lambda _r: bad)
            })
            cfg = CodeforgeConfig(
                workspace_root=root,
                routing_policy="always_small",
                max_repair_iterations=3,
                beam_width=1,
                enable_static_gate=False,
                allow_escalation=False,
                enable_adversarial_tests=False,
            )
            with Orchestrator(cfg, registry=reg) as orch:
                res = orch.solve(
                    TaskSpec(task_id="dup", description="Fix f", test_command=[sys.executable, "-m", "unittest", "tests/test_m.py"])
                )
            self.assertFalse(res.success)
            self.assertEqual(res.model_calls, 3)
            # Duplicate identical edits on attempts 1 & 2 are skipped before sandbox re-execution
            self.assertEqual(res.iterations, 1)

    def test_cee_pro_retrieval_and_four_way_ablation(self) -> None:
        pro_metrics = run_retrieval_experiment(token_budget=1200, suite="cee_pro")
        by_s = {m.strategy: m for m in pro_metrics}
        self.assertGreater(by_s["structural_graph"].target_file_recall, by_s["sequential"].target_file_recall)
        self.assertGreater(by_s["structural_graph"].token_reduction_vs_sequential_pct, 50.0)

        ablation = run_four_way_ablation(suite="cee_20")
        self.assertEqual(ablation["tasks_count"], 20)
        by_lbl = {row["label"]: row for row in ablation["summaries"]}
        self.assertGreater(
            by_lbl["codeforge_small_engine"]["success_rate"],
            by_lbl["raw_small_single_pass"]["success_rate"],
        )
        self.assertEqual(by_lbl["codeforge_hybrid_router"]["tasks_passed"], 20)
        self.assertLess(
            by_lbl["codeforge_hybrid_router"]["cost_per_successful_task"],
            by_lbl["raw_strong_single_pass"]["cost_per_successful_task"],
        )

    def test_headless_engine_sdk_and_http_router(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tests").mkdir()
            (root / "calc.py").write_text("def old_add(a, b):\n    return a + b\n", encoding="utf-8")
            (root / "tests" / "test_calc.py").write_text(
                "import unittest\nfrom calc import old_add\nclass T(unittest.TestCase):\n"
                "    def test_a(self): self.assertEqual(old_add(1, 2), 3)\n",
                encoding="utf-8",
            )
            with CodeforgeEngine(root) as engine:
                self.assertEqual(handle_api_request(engine, "GET", "/health")[0], 200)
                st, idx_data = handle_api_request(engine, "POST", "/v1/index", {})
                self.assertEqual(st, 200)
                self.assertEqual(idx_data["total_files"], 2)

                st, ret = handle_api_request(engine, "POST", "/v1/retrieve", {"query": "old_add"})
                self.assertEqual(st, 200)
                self.assertGreaterEqual(ret["total_tokens"], 1)

                st, solved = handle_api_request(
                    engine,
                    "POST",
                    "/v1/solve",
                    {
                        "description": "Rename old_add to sum_two",
                        "test_command": [sys.executable, "-m", "unittest", "tests/test_calc.py"],
                        "apply_to_workspace": True,
                    },
                )
                self.assertEqual(st, 200)
                self.assertTrue(solved["success"])
                self.assertEqual(solved["model_calls"], 0)
                self.assertIn("def sum_two", (root / "calc.py").read_text(encoding="utf-8"))

                st, met = handle_api_request(engine, "GET", "/v1/metrics")
                self.assertEqual(st, 200)
                self.assertEqual(met["memory"]["successful_episodes"], 1)


if __name__ == "__main__":
    unittest.main()
