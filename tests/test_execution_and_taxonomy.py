"""Tests for sandbox isolation, failure taxonomy, regression detection, and adversarial probes."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

from codeforge.core.state import FailureCategory, FileEdit
from codeforge.execution.failure_taxonomy import classify_failure, extract_localized_error
from codeforge.execution.sandbox import SubprocessSandbox
from codeforge.execution.test_runner import TestRunner
from codeforge.verification.adversarial import AdversarialProbeGenerator


class TestExecutionAndTaxonomy(unittest.TestCase):
    def test_sandbox_strips_secret_env_vars_and_enforces_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "probe.py").write_text("print('ok')\n", encoding="utf-8")
            os.environ["CODEFORGE_DUMMY_SECRET"] = "top-secret-value"
            try:
                sbx = SubprocessSandbox(timeout_seconds=1.0)
                res = sbx.run_with_edits(
                    root,
                    [],
                    [sys.executable, "-c", "import os; print(os.environ.get('CODEFORGE_DUMMY_SECRET', 'SCRUBBED'))"],
                )
                self.assertEqual(res.exit_code, 0)
                self.assertEqual(res.stdout.strip(), "SCRUBBED")

                timeout_res = sbx.run_with_edits(
                    root,
                    [],
                    [sys.executable, "-c", "import time; time.sleep(3)"],
                )
                self.assertTrue(timeout_res.timed_out)
                self.assertNotEqual(timeout_res.exit_code, 0)
            finally:
                os.environ.pop("CODEFORGE_DUMMY_SECRET", None)

    def test_failure_taxonomy_and_regression_detection(self) -> None:
        self.assertEqual(
            classify_failure("", "SyntaxError: invalid syntax", exit_code=1),
            FailureCategory.SYNTAX,
        )
        self.assertEqual(
            classify_failure("", "TypeError: unsupported operand", exit_code=1),
            FailureCategory.TYPE,
        )
        self.assertEqual(
            classify_failure("", "ModuleNotFoundError: No module named 'foo'", exit_code=1),
            FailureCategory.DEPENDENCY,
        )
        self.assertEqual(
            classify_failure("", "AssertionError: 1 != 2", exit_code=1, regression_count=1),
            FailureCategory.REGRESSION,
        )
        loc = extract_localized_error("", 'File "x.py", line 3, in fn\nAssertionError: bad\n')
        self.assertIn("AssertionError", loc)

    def test_runner_and_adversarial_probes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tests").mkdir()
            (root / "calc.py").write_text(
                "def safe_div(a: int, b: int) -> float:\n"
                "    return a / b\n",
                encoding="utf-8",
            )
            (root / "tests" / "test_calc.py").write_text(
                "import unittest\nfrom calc import safe_div\n\n"
                "class TestCalc(unittest.TestCase):\n"
                "    def test_div(self):\n"
                "        self.assertEqual(safe_div(4, 2), 2.0)\n",
                encoding="utf-8",
            )

            runner = TestRunner()
            baseline = runner.capture_baseline_failures(root)
            self.assertEqual(baseline, set())

            # Patch introducing a regression in test_div
            bad_edit = [FileEdit(path="calc.py", new_content="def safe_div(a: int, b: int) -> float:\n    return 999.0\n")]
            out = runner.verify(root, bad_edit, baseline_failures=baseline)
            self.assertFalse(out.passed)
            self.assertEqual(out.regression_count, 1)
            self.assertEqual(out.failure_category, FailureCategory.REGRESSION)

            # Adversarial probe catches ZeroDivisionError when b=0 on unguarded safe_div
            adv = AdversarialProbeGenerator().probe(
                root,
                [FileEdit(path="calc.py", new_content="def safe_div(a: int, b: int) -> float:\n    return a / b\n")],
            )
            self.assertGreater(adv.probes_generated, 0)
            self.assertGreater(adv.probes_failed, 0)


if __name__ == "__main__":
    unittest.main()
