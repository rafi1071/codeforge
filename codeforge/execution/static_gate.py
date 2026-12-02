"""Sub-10ms deterministic static pruning gate using AST, compile checks, and optional ruff."""

from __future__ import annotations

import ast
import builtins
import shutil
import subprocess
import time
from pathlib import Path

from codeforge.core.state import FileEdit, StaticGateResult
from codeforge.execution.patcher import validate_rel_path

_BUILTIN_NAMES = frozenset(dir(builtins)) | {"__name__", "__file__", "__doc__", "__package__", "__spec__"}
_DANGEROUS_CALLS = frozenset({"eval", "exec"})


class StaticPruningGate:
    """Fast static verifier that rejects syntax, scope, and unsafe-call errors before sandbox runs."""

    def __init__(self, use_ruff_if_available: bool = False) -> None:
        self.ruff_bin = shutil.which("ruff") if use_ruff_if_available else None

    def check(self, workspace_root: Path, edits: list[FileEdit]) -> StaticGateResult:
        """Validate proposed edits deterministically and return pass/fail with diagnostics."""
        t0 = time.perf_counter()
        errors: list[str] = []
        warnings: list[str] = []

        if not edits:
            return StaticGateResult(
                passed=False,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                errors=["Empty edit set produced."],
            )

        for edit in edits:
            try:
                validate_rel_path(workspace_root, edit.path)
            except ValueError as exc:
                errors.append(str(exc))
                continue

            if not edit.path.endswith(".py"):
                continue

            try:
                tree = ast.parse(edit.new_content, filename=edit.path)
                compile(tree, edit.path, "exec")
            except SyntaxError as exc:
                errors.append(f"SyntaxError in {edit.path}:{exc.lineno}: {exc.msg}")
                continue

            undef_errors, danger_warnings = self._analyze_ast(edit.path, tree)
            errors.extend(undef_errors)
            warnings.extend(danger_warnings)

        if not errors and self.ruff_bin:
            ruff_issues = self._run_ruff(workspace_root, edits)
            warnings.extend(ruff_issues)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return StaticGateResult(
            passed=len(errors) == 0,
            elapsed_ms=elapsed_ms,
            errors=errors,
            warnings=warnings,
        )

    def _analyze_ast(self, path: str, tree: ast.Module) -> tuple[list[str], list[str]]:
        errors: list[str] = []
        warnings: list[str] = []

        defined_module = self._collect_scope_bindings(tree.body) | _BUILTIN_NAMES

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in _DANGEROUS_CALLS:
                    warnings.append(f"Security warning in {path}:{node.lineno}: call to {node.func.id}()")
                if isinstance(node.func, ast.Attribute) and node.func.attr == "system":
                    warnings.append(f"Security warning in {path}:{node.lineno}: call to .system()")
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        warnings.append(f"Security warning in {path}:{node.lineno}: subprocess shell=True")

        # Skip module-level undefined check when module star-imports exist
        if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in tree.body):
            return errors, warnings

        # Check top-level and function-level obvious undefined names in conservative fashion
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                errors.extend(self._check_func_undefined(path, node, defined_module))
            elif isinstance(node, ast.ClassDef):
                cls_bindings = defined_module | {node.name}
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        errors.extend(self._check_func_undefined(path, item, cls_bindings))
        return errors, warnings

    @staticmethod
    def _collect_arg_names(args: ast.arguments) -> set[str]:
        names = {
            arg.arg
            for arg in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
        }
        if args.vararg:
            names.add(args.vararg.arg)
        if args.kwarg:
            names.add(args.kwarg.arg)
        return names

    def _check_func_undefined(
        self,
        path: str,
        func: ast.FunctionDef | ast.AsyncFunctionDef,
        outer_names: set[str],
    ) -> list[str]:
        # Skip when star-imports exist inside the function
        if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(func)):
            return []

        local_names = set(outer_names) | self._collect_arg_names(func.args)
        local_names |= self._collect_scope_bindings(func.body)

        # Include comprehension, closure, lambda, exception, and pattern-match bindings
        for node in ast.walk(func):
            if isinstance(node, ast.comprehension):
                local_names |= self._extract_target_names(node.target)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                local_names.add(node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not func:
                local_names.add(node.name)
                local_names |= self._collect_arg_names(node.args)
            elif isinstance(node, ast.ClassDef):
                local_names.add(node.name)
            elif isinstance(node, ast.Lambda):
                local_names |= self._collect_arg_names(node.args)
            elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
                local_names.add(node.name)
            elif isinstance(node, ast.MatchMapping) and node.rest:
                local_names.add(node.rest)

        errors: list[str] = []
        seen: set[str] = set()
        for node in ast.walk(func):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id not in local_names and node.id not in seen:
                    seen.add(node.id)
                    errors.append(
                        f"Undefined name '{node.id}' in {path}:{node.lineno} inside {func.name}()"
                    )
        return errors

    def _collect_scope_bindings(self, stmts: list[ast.stmt]) -> set[str]:
        names: set[str] = set()
        for node in ast.walk(ast.Module(body=stmts, type_ignores=[])):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    names.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        names.add(alias.asname or alias.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    names |= self._extract_target_names(t)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                names |= self._extract_target_names(node.target)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                names |= self._extract_target_names(node.target)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars:
                        names |= self._extract_target_names(item.optional_vars)
            elif isinstance(node, ast.NamedExpr):
                names |= self._extract_target_names(node.target)
        return names

    @staticmethod
    def _extract_target_names(target: ast.AST) -> set[str]:
        out: set[str] = set()
        for node in ast.walk(target):
            if isinstance(node, ast.Name):
                out.add(node.id)
        return out

    def _run_ruff(self, workspace_root: Path, edits: list[FileEdit]) -> list[str]:
        if not self.ruff_bin:
            return []
        py_files = [str(workspace_root / e.path) for e in edits if e.path.endswith(".py") and (workspace_root / e.path).exists()]
        if not py_files:
            return []
        try:
            proc = subprocess.run(
                [self.ruff_bin, "check", "--quiet", *py_files],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if proc.stdout.strip():
                return proc.stdout.strip().splitlines()[:5]
        except Exception:
            pass
        return []
