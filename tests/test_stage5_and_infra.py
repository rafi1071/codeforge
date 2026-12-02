"""Tests for RepoMap, DockerSandbox command hardening, frontier tree search, OSS loader, and Stage-5 GRPO dataset/reward."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

from codeforge.cli import main as cli_main
from codeforge.config import DEFAULT_TIERS, CodeforgeConfig
from codeforge.core.orchestrator import Orchestrator
from codeforge.core.state import StrategyTier, TaskSpec
from codeforge.evaluation.live_benchmark import _infer_tier_pricing
from codeforge.evaluation.oss_benchmark import OSSTaskInstance, evaluate_oss_tasks, load_oss_tasks_jsonl, run_oss_ablation
from codeforge.execution.docker_sandbox import DockerSandbox, select_sandbox_backend
from codeforge.learning.dataset_builder import export_training_datasets, score_completion_reward
from codeforge.learning.grpo_trainer import GRPOTrainConfig, build_grpo_reward_fn
from codeforge.models.adapters import ScriptedModelAdapter, TieredModelRegistry
from codeforge.models.base import ModelRequest
from codeforge.repository.repo_map import RepoMapBuilder
from codeforge.repository.store import RepositoryGraphStore


class TestStage5AndInfra(unittest.TestCase):
    def test_repo_map_ranks_by_dependency_centrality(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            (root / "core.py").write_text("def core_fn(x: int) -> int:\n    return x\n", encoding="utf-8")
            (root / "svc_a.py").write_text("from core import core_fn\ndef a(): return core_fn(1)\n", encoding="utf-8")
            (root / "svc_b.py").write_text("from core import core_fn\ndef b(): return core_fn(2)\n", encoding="utf-8")
            (root / "leaf.py").write_text("def z(): return 0\n", encoding="utf-8")

            with RepositoryGraphStore(Path(tmp) / "g.db") as store:
                store.index_workspace(root)
                rmap = RepoMapBuilder(store).build(max_tokens=300)
                self.assertIn("core.py", rmap)
                self.assertLess(rmap.index("core.py"), rmap.index("leaf.py"))

    def test_docker_sandbox_command_and_fallback(self) -> None:
        dkr = DockerSandbox(image="python:3.11-slim")
        cmd = dkr.build_docker_command(Path("."), [sys.executable, "-m", "pytest", "-q"])
        self.assertIn("--network=none", cmd)
        self.assertIn("--memory=512m", cmd)
        self.assertEqual(cmd[-4:], ["python3", "-m", "pytest", "-q"])
        # On hosts without Docker daemon, select_sandbox_backend safely returns SubprocessSandbox
        sbx = select_sandbox_backend(prefer_docker=False)
        self.assertEqual(type(sbx).__name__, "SubprocessSandbox")

    def test_frontier_tree_search_uses_second_branch_when_first_exhausted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "tests").mkdir(parents=True)
            (root / "fn.py").write_text("def val(x: int) -> int:\n    return 0\n", encoding="utf-8")
            (root / "tests" / "test_fn.py").write_text(
                "import unittest\nfrom fn import val\nclass T(unittest.TestCase):\n"
                "    def test_v(self):\n"
                "        self.assertEqual(val(2), 4)\n"
                "        self.assertEqual(val(3), 9)\n",
                encoding="utf-8",
            )

            def beam_responder(req: ModelRequest) -> str:
                if req.attempt == 0:
                    sample_idx = req.metadata.get("sample_idx", 0)
                    if sample_idx == 0:
                        # Passes 1/2 assertions (val(2)==4) -> initially top branch
                        return json.dumps({"edits": [{"path": "fn.py", "new_content": "def val(x: int) -> int:\n    return x * 2\n"}]})
                    # Sample 1 fails both assertions initially
                    return json.dumps({"edits": [{"path": "fn.py", "new_content": "def val(x: int) -> int:\n    return x + 1\n"}]})
                if "return x * 2" in req.user_prompt:
                    # Repairing branch 0 keeps failing -> forces frontier to try branch 1
                    return json.dumps({"edits": [{"path": "fn.py", "new_content": "def val(x: int) -> int:\n    return x * 2 + 0\n"}]})
                # Repairing branch 1 succeeds
                return json.dumps({"edits": [{"path": "fn.py", "new_content": "def val(x: int) -> int:\n    return x * x\n"}]})

            reg = TieredModelRegistry({
                StrategyTier.SMALL_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["small_model"], beam_responder)
            })
            cfg = CodeforgeConfig(
                workspace_root=root,
                routing_policy="always_small",
                beam_width=2,
                max_repair_iterations=3,
                enable_adversarial_tests=False,
            )
            with Orchestrator(cfg, registry=reg) as orch:
                res = orch.solve(
                    TaskSpec(task_id="tree", description="Fix val in fn.py", target_files=["fn.py"], test_command=[sys.executable, "-m", "unittest", "tests/test_fn.py"])
                )
            self.assertTrue(res.success)
            self.assertEqual(res.iterations, 4)

    def test_oss_jsonl_loader_and_stage5_dataset_reward(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            oss_repo = tmp_path / "oss_repo"
            (oss_repo / "tests").mkdir(parents=True)
            (oss_repo / "mathlib.py").write_text("def double(n: int) -> int:\n    return n\n", encoding="utf-8")
            (oss_repo / "tests" / "test_mathlib.py").write_text(
                "import unittest\nfrom mathlib import double\nclass T(unittest.TestCase):\n"
                "    def test_d(self): self.assertEqual(double(5), 10)\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "init", "-q"], cwd=str(oss_repo), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(oss_repo), check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(oss_repo), check=True)
            subprocess.run(["git", "add", "."], cwd=str(oss_repo), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(oss_repo), check=True)

            jsonl = tmp_path / "oss_tasks.jsonl"
            jsonl.write_text(
                json.dumps({
                    "instance_id": "oss-1",
                    "repo": str(oss_repo),
                    "base_commit": "HEAD",
                    "problem_statement": "Fix double in mathlib.py",
                    "test_command": [sys.executable, "-m", "unittest", "tests/test_mathlib.py"],
                    "target_files": ["mathlib.py"],
                }) + "\n",
                encoding="utf-8",
            )
            instances = load_oss_tasks_jsonl(jsonl)
            self.assertEqual(len(instances), 1)

            good_json = json.dumps({"reasoning": "multiply by 2", "edits": [{"path": "mathlib.py", "new_content": "def double(n: int) -> int:\n    return n * 2\n"}]})
            reg = TieredModelRegistry({
                StrategyTier.SMALL_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["small_model"], lambda _r: good_json)
            })
            summary, _ = evaluate_oss_tasks(instances, reg, routing_policy="always_small")
            self.assertEqual(summary.tasks_passed, 1)

            # Verify dense Stage-5 GRPO reward scoring
            self.assertEqual(score_completion_reward("not valid patch", oss_repo, use_sandbox=False), -1.0)
            bad_syntax = json.dumps({"edits": [{"path": "mathlib.py", "new_content": "def double(:\n"}]})
            self.assertEqual(score_completion_reward(bad_syntax, oss_repo, use_sandbox=False), -0.3)
            full_reward = score_completion_reward(
                good_json,
                oss_repo,
                test_command=[sys.executable, "-m", "unittest", "tests/test_mathlib.py"],
                use_sandbox=True,
            )
            self.assertEqual(full_reward, 2.0)

            # Verify Stage-5 SFT, GRPO & DPO dataset exporter + sandboxed GRPO reward callback
            traj = tmp_path / "trajectories.jsonl"
            rec_win = {
                "task_id": "oss-1",
                "success": True,
                "strategy_used": "small_model",
                "solution_strategy": "surgical_single_fn",
                "test_command": [sys.executable, "-m", "unittest", "tests/test_mathlib.py"],
                "target_files": ["mathlib.py"],
                "prompt": "Fix double",
                "verified_edits": [{"path": "mathlib.py", "new_content": "def double(n: int) -> int:\n    return n * 2\n", "rationale": "fix"}],
                "candidate_traces": [
                    {
                        "solution_strategy": "broad_rewrite",
                        "exec_passed": False,
                        "failure_category": "regression",
                        "reasoning_trace": "wrong return",
                        "edits": [{"path": "mathlib.py", "new_content": "def double(n: int) -> int:\n    return n + 1\n"}],
                    },
                    {"solution_strategy": "surgical_single_fn", "exec_passed": True, "reasoning_trace": "multiply by 2"},
                ],
            }
            rec_fail = {
                "task_id": "oss-2",
                "success": False,
                "strategy_used": "small_model",
                "target_files": ["mathlib.py"],
                "test_command": [sys.executable, "-m", "unittest", "tests/test_mathlib.py"],
                "prompt": "Fix triple",
                "verified_edits": [],
                "candidate_traces": [],
            }
            traj.write_text(
                json.dumps(rec_win) + "\n" + json.dumps(rec_win) + "\n" + json.dumps(rec_fail) + "\n",
                encoding="utf-8",
            )
            ds_sum = export_training_datasets(traj, tmp_path / "datasets")
            self.assertEqual(ds_sum.raw_records, 3)
            self.assertEqual(ds_sum.deduped_sft_examples, 1)
            self.assertEqual(ds_sum.grpo_prompts, 2)
            self.assertEqual(ds_sum.dpo_pairs, 1)
            self.assertTrue(Path(ds_sum.dpo_path).exists())

            reward_fn = build_grpo_reward_fn(GRPOTrainConfig(use_sandbox=True), oss_repo)
            grpo_scores = reward_fn(
                ["not a patch", bad_syntax, good_json],
                test_command=[
                    [sys.executable, "-m", "unittest", "tests/test_mathlib.py"],
                    [sys.executable, "-m", "unittest", "tests/test_mathlib.py"],
                    [sys.executable, "-m", "unittest", "tests/test_mathlib.py"],
                ],
                expected_files=[["mathlib.py"], ["mathlib.py"], ["mathlib.py"]],
            )
            self.assertEqual(grpo_scores, [-1.0, -0.3, 2.0])

            # Verify 4-way OSS ablation and exp-oss CLI runner
            full_reg = TieredModelRegistry({
                StrategyTier.SMALL_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["small_model"], lambda r: "bad" if r.attempt == 0 else good_json),
                StrategyTier.MEDIUM_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["medium_model"], lambda _r: good_json),
                StrategyTier.STRONG_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["strong_model"], lambda _r: good_json),
            })
            oss_report = run_oss_ablation(instances, full_reg, output_dir=tmp_path / "oss_abl")
            self.assertEqual(oss_report["suite"], "oss_jsonl")
            self.assertTrue((tmp_path / "oss_abl" / "oss_ablation.md").exists())
            by_lbl = {row["label"]: row for row in oss_report["summaries"]}
            self.assertEqual(by_lbl["raw_small_single_pass"]["tasks_passed"], 0)
            self.assertEqual(by_lbl["codeforge_small_engine"]["tasks_passed"], 1)

            with patch("codeforge.cli.build_live_registry", return_value=full_reg):
                rc = cli_main(["exp-oss", "--tasks", str(jsonl), "--provider", "gemini", "--out", str(tmp_path / "oss_cli")])
            self.assertEqual(rc, 0)
            self.assertTrue((tmp_path / "oss_cli" / "oss_ablation.json").exists())

    def test_curated_oss_tasks_src_layout_hidden_verification_and_pricing(self) -> None:
        curated_path = Path(__file__).resolve().parents[1] / "research" / "oss_tasks.jsonl"
        curated = load_oss_tasks_jsonl(curated_path)
        self.assertEqual(len(curated), 6)
        self.assertTrue(all(item.verification_commit and item.verification_paths for item in curated))

        self.assertEqual(
            _infer_tier_pricing("gemini", "gemini-2.5-pro", DEFAULT_TIERS["strong_model"]),
            (1.25, 10.0),
        )
        self.assertEqual(
            _infer_tier_pricing("gemini", "gemini-2.5-flash", DEFAULT_TIERS["small_model"]),
            (0.15, 0.60),
        )

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "src_oss_repo"
            pkg = repo / "src" / "pkglib"
            pkg.mkdir(parents=True)
            subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test User"], check=True, capture_output=True)

            (pkg / "__init__.py").write_text("def add_one(x: int) -> int:\n    return x\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "base buggy src layout"], check=True, capture_output=True)
            base_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            tests_dir = repo / "tests"
            tests_dir.mkdir()
            (tests_dir / "test_pkglib.py").write_text(
                "import unittest\n"
                "from pkglib import add_one\n\n"
                "class TestPkgLib(unittest.TestCase):\n"
                "    def test_add_one(self) -> None:\n"
                "        self.assertEqual(add_one(4), 5)\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "add hidden regression test"], check=True, capture_output=True)
            ver_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            inst = OSSTaskInstance(
                instance_id="src_hidden_test",
                repo=str(repo),
                base_commit=base_sha,
                verification_commit=ver_sha,
                verification_paths=["tests/test_pkglib.py"],
                problem_statement="add_one(4) returns 4 instead of 5",
                test_command=[sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_pkglib.py"],
                target_files=["src/pkglib/__init__.py"],
            )

            seen_prompts: list[str] = []

            def _bad_resp(req: ModelRequest) -> str:
                seen_prompts.append(req.user_prompt)
                return "no edits"

            bad_reg = TieredModelRegistry({
                StrategyTier.SMALL_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["small_model"], _bad_resp),
                StrategyTier.MEDIUM_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["medium_model"], _bad_resp),
                StrategyTier.STRONG_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["strong_model"], _bad_resp),
            })
            bad_summary, bad_results = evaluate_oss_tasks([inst], bad_reg)
            self.assertEqual(bad_summary.tasks_passed, 0)
            self.assertFalse(bad_results[0].success)
            self.assertTrue(seen_prompts)
            self.assertNotIn("test_add_one", seen_prompts[0])

            good_json = json.dumps({
                "edits": [
                    {
                        "path": "src/pkglib/__init__.py",
                        "new_content": "def add_one(x: int) -> int:\n    return x + 1\n",
                    }
                ]
            })
            good_reg = TieredModelRegistry({
                StrategyTier.SMALL_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["small_model"], lambda _r: good_json),
                StrategyTier.MEDIUM_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["medium_model"], lambda _r: good_json),
                StrategyTier.STRONG_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["strong_model"], lambda _r: good_json),
            })
            good_summary, good_results = evaluate_oss_tasks([inst], good_reg)
            self.assertEqual(good_summary.tasks_passed, 1)
            self.assertTrue(good_results[0].success)


if __name__ == "__main__":
    unittest.main()
