"""Tests for deterministic AST tools and the sub-10ms static pruning gate."""

import tempfile
import unittest
from pathlib import Path

from codeforge.core.state import FileEdit
from codeforge.execution.patcher import parse_model_edits, validate_rel_path
from codeforge.execution.static_gate import StaticPruningGate
from codeforge.intelligence.ast_tools import DeterministicToolbox


class TestAstToolsAndStaticGate(unittest.TestCase):
    def test_token_safe_rename_ignores_strings_and_substrings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mod.py").write_text(
                'def calc_fee(x):\n'
                '    calc_fee_extra = x + 1\n'
                '    label = "calc_fee"\n'
                '    # calc_fee comment\n'
                '    return calc_fee_extra + x\n\n'
                'RES = calc_fee(2)\n',
                encoding="utf-8",
            )
            toolbox = DeterministicToolbox()
            edits = toolbox.rename_symbol(root, "calc_fee", "compute_fee")
            self.assertEqual(len(edits), 1)
            new_src = edits[0].new_content
            self.assertIn("def compute_fee(x):", new_src)
            self.assertIn("RES = compute_fee(2)", new_src)
            self.assertIn("calc_fee_extra", new_src)
            self.assertIn('"calc_fee"', new_src)
            self.assertIn("# calc_fee comment", new_src)

    def test_remove_unused_imports_preserves_used_and_noqa(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "clean.py").write_text(
                "import os\n"
                "import sys  # noqa\n"
                "import math\n\n"
                "def area(r):\n"
                "    return math.pi * r * r\n",
                encoding="utf-8",
            )
            edits = DeterministicToolbox().remove_unused_imports(root)
            self.assertEqual(len(edits), 1)
            self.assertNotIn("import os", edits[0].new_content)
            self.assertIn("import sys", edits[0].new_content)
            self.assertIn("import math", edits[0].new_content)

    def test_static_gate_rejects_syntax_undefined_and_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gate = StaticPruningGate()

            bad_syntax = gate.check(root, [FileEdit(path="a.py", new_content="def f(:\n pass\n")])
            self.assertFalse(bad_syntax.passed)
            self.assertTrue(any("SyntaxError" in e for e in bad_syntax.errors))

            bad_undef = gate.check(
                root,
                [FileEdit(path="a.py", new_content="def f(x):\n    return x + missing_var\n")],
            )
            self.assertFalse(bad_undef.passed)
            self.assertTrue(any("missing_var" in e for e in bad_undef.errors))

            good = gate.check(
                root,
                [FileEdit(path="a.py", new_content="def f(x: int) -> int:\n    return eval('x')\n")],
            )
            self.assertTrue(good.passed)
            self.assertTrue(any("eval" in w for w in good.warnings))

            closure_ok = gate.check(
                root,
                [
                    FileEdit(
                        path="b.py",
                        new_content=(
                            "def outer(items):\n"
                            "    def decorator(func):\n"
                            "        return func\n"
                            "    return decorator(sorted(items, key=lambda obj: obj))\n"
                        ),
                    )
                ],
            )
            self.assertTrue(closure_ok.passed)
            self.assertEqual(closure_ok.errors, [])

            with self.assertRaises(ValueError):
                validate_rel_path(root, "../escape.py")

    def test_parse_search_replace_and_json_edits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "x.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            sr = (
                "<<<PATCH: x.py>>>\n<<<SEARCH>>>\n    return a - b\n<<<REPLACE>>>\n    return a + b\n<<<END_PATCH>>>"
            )
            edits = parse_model_edits(sr, root)
            self.assertEqual(len(edits), 1)
            self.assertIn("return a + b", edits[0].new_content)

            md_heading = "File: `x.py`\n```python\ndef add(a, b):\n    return a + b\n```"
            edits_heading = parse_model_edits(md_heading, root)
            self.assertEqual(len(edits_heading), 1)
            self.assertEqual(edits_heading[0].path, "x.py")

            md_inside = "```python\n# x.py\ndef add(a, b):\n    return a + b\n```"
            edits_inside = parse_model_edits(md_inside, root)
            self.assertEqual(len(edits_inside), 1)
            self.assertEqual(edits_inside[0].path, "x.py")

            no_colon = "<<<PATCH x.py>>>\n<<<SEARCH>>>\n    return a - b\n<<<REPLACE>>>\n    return a + b\n<<<END_PATCH>>>"
            edits_nocolon = parse_model_edits(no_colon, root)
            self.assertEqual(len(edits_nocolon), 1)
            self.assertIn("return a + b", edits_nocolon[0].new_content)

            eq_sep = "<<<PATCH: x.py>>>\n<<<SEARCH\n    return a - b\n=======\n    return a + b\n>>>>>>>"
            edits_eq = parse_model_edits(eq_sep, root)
            self.assertEqual(len(edits_eq), 1)
            self.assertIn("return a + b", edits_eq[0].new_content)


if __name__ == "__main__":
    unittest.main()
