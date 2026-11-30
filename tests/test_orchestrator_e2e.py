"""End-to-end Orchestrator tests: zero-token AST rename, repair loop, escalation, and logging."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from codeforge.config import DEFAULT_TIERS, CodeforgeConfig
from codeforge.core.orchestrator import Orchestrator
from codeforge.core.state import StrategyTier, TaskSpec
from codeforge.models.adapters import ScriptedModelAdapter, TieredModelRegistry
from codeforge.models.base import ModelRequest


class TestOrchestratorE2E(unittest.TestCase):
    def test_deterministic_zero_token_solve_and_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "tests").mkdir(parents=True)
            (root / "mod.py").write_text("def old_fn(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
            (root / "tests" / "test_mod.py").write_text(
                "import unittest\nfrom mod import old_fn\n\n"
                "class T(unittest.TestCase):\n"
                "    def test_v(self):\n        self.assertEqual(old_fn(2), 3)\n",
                encoding="utf-8",
            )

            cfg = CodeforgeConfig(workspace_root=root, enable_adversarial_tests=False)
            with Orchestrator(cfg) as orch:
                res = orch.solve(
                    TaskSpec(
                        task_id="det-rename",
                        description="Rename old_fn to new_fn",
                        test_command=[sys.executable, "-m", "unittest", "tests/test_mod.py", "-v"],
                    ),
                    apply_to_workspace=True,
                )

            self.assertTrue(res.success)
            self.assertEqual(res.strategy_used, StrategyTier.DETERMINISTIC_TOOL)
            self.assertEqual(res.model_calls, 0)
            self.assertEqual(res.input_tokens, 0)
            self.assertIn("def new_fn", (root / "mod.py").read_text(encoding="utf-8"))
            self.assertIn("from mod import new_fn", (root / "tests" / "test_mod.py").read_text(encoding="utf-8"))

    def test_static_gate_repair_and_escalation_trajectory_logging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "tests").mkdir(parents=True)
            (root / "algo.py").write_text(
                "def clamp(val: int, lo: int, hi: int) -> int:\n    return val\n",
                encoding="utf-8",
            )
            (root / "tests" / "test_algo.py").write_text(
                "import unittest\nfrom algo import clamp\n\n"
                "class T(unittest.TestCase):\n"
                "    def test_clamp(self):\n"
                "        self.assertEqual(clamp(-5, 0, 10), 0)\n"
                "        self.assertEqual(clamp(15, 0, 10), 10)\n"
                "        self.assertEqual(clamp(5, 0, 10), 5)\n",
                encoding="utf-8",
            )

            def small_responder(req: ModelRequest) -> str:
                if req.attempt == 0:
                    # Fails static gate before even spawning sandbox!
                    return json.dumps({
                        "reasoning": "syntax error test",
                        "edits": [{"path": "algo.py", "new_content": "def clamp(val, lo, hi):\n return (\n"}],
                    })
                # Second attempt passes static gate but has logic bug -> triggers escalation
                return json.dumps({
                    "reasoning": "wrong upper bound",
                    "edits": [{"path": "algo.py", "new_content": "def clamp(val: int, lo: int, hi: int) -> int:\n    return max(lo, val)\n"}],
                })

            def strong_responder(_req: ModelRequest) -> str:
                return json.dumps({
                    "reasoning": "verified clamp",
                    "edits": [{"path": "algo.py", "new_content": "def clamp(val: int, lo: int, hi: int) -> int:\n    return max(lo, min(hi, val))\n"}],
                })

            registry = TieredModelRegistry(
                {
                    StrategyTier.SMALL_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["small_model"], small_responder),
                    StrategyTier.STRONG_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["strong_model"], strong_responder),
                }
            )
            cfg = CodeforgeConfig(
                workspace_root=root,
                routing_policy="always_small",
                max_repair_iterations=2,
                beam_width=1,
                enable_adversarial_tests=True,
                log_trajectories=True,
            )
            # Use rule policy so escalation ladder includes strong_model after small_model fails
            cfg.routing_policy = "rule"
            with Orchestrator(cfg, registry=registry) as orch:
                res = orch.solve(
                    TaskSpec(
                        task_id="fix-clamp",
                        description="Fix clamp in algo.py",
                        target_files=["algo.py"],
                        test_command=[sys.executable, "-m", "unittest", "tests/test_algo.py", "-v"],
                    ),
                    apply_to_workspace=True,
                )

            self.assertTrue(res.success)
            self.assertEqual(res.strategy_used, StrategyTier.STRONG_MODEL)
            self.assertGreaterEqual(res.escalations, 1)
            self.assertGreater(res.adversarial_probes_total, 0)
            self.assertEqual(res.adversarial_probes_passed, res.adversarial_probes_total)

            traj_path = root / ".codeforge" / "trajectories.jsonl"
            self.assertTrue(traj_path.exists())
            lines = traj_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0])
            self.assertTrue(record["success"])
            self.assertGreaterEqual(len(record["candidate_traces"]), 3)


if __name__ == "__main__":
    unittest.main()
