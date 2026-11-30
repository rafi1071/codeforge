"""Deterministic AST-driven edge-case probe generator for verification hardening."""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass, field
from pathlib import Path

from codeforge.core.state import FileEdit
from codeforge.execution.sandbox import SubprocessSandbox


@dataclass(frozen=True)
class AdversarialReport:
    """Results of boundary/crash probes run against edited functions."""

    probes_generated: int
    probes_passed: int
    probes_failed: int
    warnings: list[str] = field(default_factory=list)


class AdversarialProbeGenerator:
    """Synthesizes lightweight crash/edge-case tests from Python type hints and signatures."""

    _EDGE_VALUES = {
        "int": ["0", "-1", "10**6"],
        "float": ["0.0", "-1.5"],
        "str": ['""', '"a"'],
        "list": ["[]"],
        "dict": ["{}"],
        "bool": ["False", "True"],
    }

    def __init__(self, timeout_seconds: float = 8.0) -> None:
        self.sandbox = SubprocessSandbox(timeout_seconds=timeout_seconds)

    def probe(self, workspace_root: Path, edits: list[FileEdit]) -> AdversarialReport:
        """Generate boundary-value calls for typed top-level functions and verify no unhandled crashes."""
        probe_cases = self._build_probe_script(edits)
        if not probe_cases:
            return AdversarialReport(probes_generated=0, probes_passed=0, probes_failed=0)

        script_body, count = probe_cases
        raw = self.sandbox.run_with_edits(
            workspace_root,
            edits,
            [sys.executable, "-c", script_body],
        )
        warnings: list[str] = []
        failed = 0
        for line in raw.stdout.splitlines():
            if line.startswith("CRASH:"):
                failed += 1
                warnings.append(line)
        passed = max(0, count - failed)
        return AdversarialReport(
            probes_generated=count,
            probes_passed=passed,
            probes_failed=failed,
            warnings=warnings,
        )

    def _build_probe_script(self, edits: list[FileEdit]) -> tuple[str, int] | None:
        calls: list[str] = []
        imports: list[str] = []
        for edit in edits:
            if not edit.path.endswith(".py") or edit.path.startswith("tests/"):
                continue
            mod = edit.path[:-3].replace("/", ".")
            if mod.endswith(".__init__"):
                mod = mod[: -len(".__init__")]
            try:
                tree = ast.parse(edit.new_content)
            except SyntaxError:
                continue

            for node in tree.body:
                if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                    continue
                arg_sets = self._arg_vectors_for_func(node)
                if not arg_sets:
                    continue
                imports.append(f"from {mod} import {node.name} as _fn_{len(imports)}")
                fn_alias = f"_fn_{len(imports) - 1}"
                for args_expr in arg_sets:
                    # ValueError/TypeError on invalid inputs (e.g., empty list) may be intentional validation;
                    # flag only unexpected runtime crashes like ZeroDivisionError, IndexError, KeyError, RecursionError
                    calls.append(
                        f"try:\n"
                        f"    {fn_alias}({args_expr})\n"
                        f"except (ValueError, TypeError):\n"
                        f"    pass\n"
                        f"except Exception as exc:\n"
                        f"    print(f'CRASH:{edit.path}:{node.name}({args_expr}) -> {{type(exc).__name__}}: {{exc}}')"
                    )

        if not calls:
            return None
        script = "\n".join(dict.fromkeys(imports)) + "\n" + "\n".join(calls)
        return script, len(calls)

    def _arg_vectors_for_func(self, func: ast.FunctionDef) -> list[str]:
        args = func.args.args
        if not args or len(args) > 3 or func.args.vararg or func.args.kwarg:
            return []

        per_arg_candidates: list[list[str]] = []
        for arg in args:
            ann = ast.unparse(arg.annotation) if arg.annotation else ""
            base_type = ann.split("[")[0].strip()
            vals = self._EDGE_VALUES.get(base_type)
            if vals is None:
                return []
            per_arg_candidates.append(vals)

        # Keep probe count small and fast: test boundary element 0 across args + all-first combo
        combos: list[str] = []
        first_combo = ", ".join(c[0] for c in per_arg_candidates)
        combos.append(first_combo)
        for idx, candidates in enumerate(per_arg_candidates):
            for alt in candidates[1:3]:
                vec = [c[0] for c in per_arg_candidates]
                vec[idx] = alt
                expr = ", ".join(vec)
                if expr not in combos:
                    combos.append(expr)
        return combos[:6]
