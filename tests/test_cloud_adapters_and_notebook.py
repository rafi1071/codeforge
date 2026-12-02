"""Tests for cloud live benchmark runner, packaging bundle, CLI exp-live, and Colab notebook validity."""

import ast
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from codeforge.cli import main as cli_main
from codeforge.config import DEFAULT_TIERS
from codeforge.core.state import StrategyTier
from codeforge.evaluation.benchmark_suite import CEEMiniBenchmark, build_calibrated_simulation_registry
from codeforge.evaluation.live_benchmark import _infer_tier_pricing, build_live_registry, run_live_routing_benchmark
from codeforge.models.adapters import GeminiAPIAdapter, ScriptedModelAdapter, TieredModelRegistry, _retry_transient
from codeforge.models.base import ModelRequest
from scripts.package_for_cloud import create_cloud_bundle


class TestCloudAdaptersAndNotebook(unittest.TestCase):
    def test_live_benchmark_runner_exports_report_and_trajectories(self) -> None:
        tasks = CEEMiniBenchmark().tasks()[:4]
        registry = build_calibrated_simulation_registry(tasks)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "live_out"
            report = run_live_routing_benchmark(
                registry=registry,
                output_dir=out_dir,
                policies=("always_strong", "rule"),
                task_limit=4,
                max_repair_iterations=2,
            )
            self.assertEqual(report["tasks_count"], 4)
            self.assertTrue((out_dir / "live_benchmark.json").exists())
            traj_file = out_dir / "trajectories.jsonl"
            self.assertTrue(traj_file.exists())
            lines = [ln for ln in traj_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 8)  # 4 tasks * 2 policies

    def test_build_live_registry_caches_shared_models_and_validates_provider(self) -> None:
        reg = build_live_registry(
            provider="transformers",
            small_model="Qwen/Qwen2.5-Coder-1.5B-Instruct",
            strong_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        )
        from codeforge.core.state import StrategyTier

        self.assertIs(reg.get(StrategyTier.MEDIUM_MODEL), reg.get(StrategyTier.STRONG_MODEL))
        with self.assertRaises(ValueError):
            build_live_registry(provider="unknown_provider")

    def test_cloud_bundle_zip_and_notebook_syntax(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        nb_path = repo_root / "notebooks" / "CODEFORGE_Cloud_GPU_Lab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)

        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            code = "".join(cell["source"])
            # Filter Colab/Jupyter shell bang and magic lines before ast.parse
            py_lines = [
                ln for ln in code.splitlines() if not ln.lstrip().startswith(("!", "%"))
            ]
            ast.parse("\n".join(py_lines))

        with tempfile.TemporaryDirectory() as tmp:
            bundle = create_cloud_bundle(repo_root, Path(tmp) / "bundle.zip")
            self.assertTrue(bundle.exists())
            with zipfile.ZipFile(bundle, "r") as zf:
                names = set(zf.namelist())
            self.assertIn("codeforge/core/orchestrator.py", names)
            self.assertIn("notebooks/CODEFORGE_Cloud_GPU_Lab.ipynb", names)
            self.assertFalse(any("__pycache__" in n or ".db" in n for n in names))

    def test_cli_doctor_runs_cleanly(self) -> None:
        self.assertEqual(cli_main(["doctor"]), 0)

    def test_gemini_3_pricing_retry_thinking_tokens_and_fail_loud_cli(self) -> None:
        self.assertEqual(
            _infer_tier_pricing("gemini", "gemini-3.5-flash-lite", DEFAULT_TIERS["small_model"]),
            (0.30, 2.50),
        )
        self.assertEqual(
            _infer_tier_pricing("gemini", "gemini-3.8-flash", DEFAULT_TIERS["strong_model"]),
            (0.75, 3.75),
        )

        # Transient 429 retries once and succeeds; permanent 404 fails immediately without sleeping
        attempts = {"n": 0}

        def _flaky() -> str:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: 1s")
            return "ok"

        with patch("codeforge.models.adapters.time.sleep") as mock_sleep:
            self.assertEqual(_retry_transient(_flaky, delays=(1.0, 2.0)), "ok")
            self.assertEqual(attempts["n"], 2)
            mock_sleep.assert_called_once()

        with patch("codeforge.models.adapters.time.sleep") as mock_sleep_404:
            with self.assertRaises(RuntimeError):
                _retry_transient(lambda: (_ for _ in ()).throw(RuntimeError("404 NOT_FOUND")))
            mock_sleep_404.assert_not_called()

        # GeminiAPIAdapter accounts for thoughts_token_count and ensures max_output_tokens >= 4096
        captured_cfg: dict[str, object] = {}

        class _Usage:
            prompt_token_count = 100
            candidates_token_count = 50
            thoughts_token_count = 200

        class _Resp:
            text = "ok"
            usage_metadata = _Usage()

        class _Models:
            @staticmethod
            def generate_content(**kwargs):
                captured_cfg.update(kwargs["config"])
                return _Resp()

        class _FakeClient:
            models = _Models()

        adapter = GeminiAPIAdapter(DEFAULT_TIERS["strong_model"])
        adapter._client = _FakeClient()
        resp = adapter.generate(
            ModelRequest(
                task_id="t1",
                tier=StrategyTier.STRONG_MODEL,
                system_prompt="sys",
                user_prompt="usr",
                max_tokens=1500,
            )
        )
        self.assertEqual(captured_cfg["max_output_tokens"], 16384)
        self.assertEqual(resp.output_tokens, 250)

        # Fail-loud CLI exit code 1 + surfaced first_error when all live model calls raise
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            repo = tpath / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@e.com"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True, capture_output=True)
            (repo / "app.py").write_text("def f():\n    return 1\n", encoding="utf-8")
            (repo / "test_app.py").write_text(
                "import unittest\nfrom app import f\nclass T(unittest.TestCase):\n    def test_f(self): self.assertEqual(f(), 2)\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
            jsonl = tpath / "tasks.jsonl"
            jsonl.write_text(
                json.dumps(
                    {
                        "instance_id": "err_1",
                        "repo": str(repo),
                        "base_commit": "HEAD",
                        "problem_statement": "f should return 2",
                        "test_command": [sys.executable, "-m", "unittest", "test_app.py"],
                        "target_files": ["app.py"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            def _boom(_req: ModelRequest) -> str:
                raise RuntimeError("404 NOT_FOUND test")

            err_reg = TieredModelRegistry({
                StrategyTier.SMALL_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["small_model"], _boom),
                StrategyTier.MEDIUM_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["medium_model"], _boom),
                StrategyTier.STRONG_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["strong_model"], _boom),
            })
            out_dir = tpath / "err_out"
            with patch("codeforge.cli.build_live_registry", return_value=err_reg):
                rc = cli_main(["exp-oss", "--tasks", str(jsonl), "--provider", "gemini", "--out", str(out_dir)])
            self.assertEqual(rc, 1)
            report = json.loads((out_dir / "oss_ablation.json").read_text(encoding="utf-8"))
            self.assertIn("404 NOT_FOUND test", str(report.get("first_error")))
            md_text = (out_dir / "oss_ablation.md").read_text(encoding="utf-8")
            self.assertIn("Model Call Error", md_text)


if __name__ == "__main__":
    unittest.main()
