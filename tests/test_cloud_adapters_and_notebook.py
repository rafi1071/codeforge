"""Tests for cloud live benchmark runner, packaging bundle, CLI exp-live, and Colab notebook validity."""

import ast
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from codeforge.cli import main as cli_main
from codeforge.evaluation.benchmark_suite import CEEMiniBenchmark, build_calibrated_simulation_registry
from codeforge.evaluation.live_benchmark import build_live_registry, run_live_routing_benchmark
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


if __name__ == "__main__":
    unittest.main()
