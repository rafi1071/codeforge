"""Sub-10ms deterministic static pruning gate using AST, compile checks, and optional ruff."""

from __future__ import annotations

import ast
import builtins
import re
import shutil
import subprocess
import time
from pathlib import Path

from codeforge.core.state import FileEdit, StaticGateResult
from codeforge.execution.patcher import validate_rel_path

_BUILTIN_NAMES = frozenset(dir(builtins)) | {"__name__", "__file__", "__doc__", "__package__", "__spec__"}
_DANGEROUS_CALLS = frozenset({"eval", "exec"})
_HEX_COLOR_RE = re.compile(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
_CSS_VAR_DEF_RE = re.compile(r"(--[a-zA-Z0-9_-]+)\s*:\s*([^;]+);")
_CSS_VAR_USE_RE = re.compile(r"var\(\s*(--[a-zA-Z0-9_-]+)\s*(?:,[^)]+)?\)")
_CSS_RULE_RE = re.compile(r"([^{}@]+)\{([^{}]+)\}")


def _hex_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast_ratio(hex1: str, hex2: str) -> float:
    l1, l2 = _hex_luminance(hex1), _hex_luminance(hex2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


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

        if any(e.path.endswith((".html", ".htm", ".css", ".js")) for e in edits):
            web_errors, web_warnings = self._check_web_edits(workspace_root, edits)
            errors.extend(web_errors)
            warnings.extend(web_warnings)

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

    def _check_web_edits(self, workspace_root: Path, edits: list[FileEdit]) -> tuple[list[str], list[str]]:
        """Deterministic UI/contrast/responsiveness gate for HTML, CSS, and JS edits."""
        errors: list[str] = []
        warnings: list[str] = []
        edited_by_ext: dict[str, list[FileEdit]] = {".html": [], ".css": [], ".js": []}
        for e in edits:
            if e.path.endswith((".html", ".htm")):
                edited_by_ext[".html"].append(e)
            elif e.path.endswith(".css"):
                edited_by_ext[".css"].append(e)
            elif e.path.endswith(".js"):
                edited_by_ext[".js"].append(e)

        html_text = "\n".join(e.new_content for e in edited_by_ext[".html"])
        if not html_text and (workspace_root / "index.html").exists():
            html_text = (workspace_root / "index.html").read_text(encoding="utf-8", errors="replace")

        css_text = "\n".join(e.new_content for e in edited_by_ext[".css"])
        if not css_text and (workspace_root / "styles.css").exists():
            css_text = (workspace_root / "styles.css").read_text(encoding="utf-8", errors="replace")

        if edited_by_ext[".css"] and css_text:
            clean_css = re.sub(r"/\*.*?\*/", "", css_text, flags=re.DOTALL)
            defined_vars = dict(_CSS_VAR_DEF_RE.findall(clean_css))
            for used_var in sorted(set(_CSS_VAR_USE_RE.findall(clean_css))):
                if used_var not in defined_vars:
                    errors.append(f"Undefined CSS variable {used_var} in styles.css.")

            if "box-sizing" not in clean_css:
                errors.append("Missing 'box-sizing: border-box' rule in CSS (prevents layout overflow).")
            if ("<canvas" in html_text or "<svg" in html_text) and "max-width" not in clean_css:
                errors.append("Missing 'max-width: 100%' responsive rule for canvas/svg elements.")
            if "<button" in html_text and not re.search(r"(?:^|[\s,}])(?:button|\.btn|\.filter-btn|\.chip)\b", clean_css):
                errors.append("HTML contains <button> elements without explicit button CSS styling.")

            def _resolve_hex(raw_val: str) -> str | None:
                val = raw_val.strip()
                m_var = _CSS_VAR_USE_RE.search(val)
                if m_var and m_var.group(1) in defined_vars:
                    val = defined_vars[m_var.group(1)]
                m_hex = _HEX_COLOR_RE.search(val)
                return m_hex.group(0) if m_hex else None

            for raw_sel, body in _CSS_RULE_RE.findall(clean_css):
                sel = " ".join(raw_sel.split())
                if sel.startswith((":root", "html", "body", ".light-theme", ".dark-theme", "[data-theme")):
                    continue
                props = {
                    k.strip().lower(): v.strip()
                    for k, v in re.findall(r"([a-zA-Z-]+)\s*:\s*([^;]+);", body)
                }
                fg_hex = _resolve_hex(props.get("color", ""))
                bg_raw = props.get("background-color") or props.get("background", "")
                bg_hex = _resolve_hex(bg_raw) if "gradient" not in bg_raw.lower() else None
                if fg_hex and bg_hex:
                    ratio = _contrast_ratio(fg_hex, bg_hex)
                    if ratio < 3.5:
                        errors.append(
                            f"Low contrast ({ratio:.1f}:1) in CSS rule '{sel}' ({fg_hex} on {bg_hex}); use >=4.5:1."
                        )
                elif bg_hex and not fg_hex and any(tok in sel.lower() for tok in ("button", ".btn", ".chip", ".filter")):
                    if _hex_luminance(bg_hex) < 0.25:
                        errors.append(
                            f"CSS rule '{sel}' sets dark background ({bg_hex}) without light 'color' (causes unreadable dark-on-dark button text)."
                        )

        for js_edit in edited_by_ext[".js"]:
            stripped = re.sub(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`", "", js_edit.new_content, flags=re.DOTALL)
            for open_ch, close_ch in (("{", "}"), ("(", ")"), ("[", "]")):
                if stripped.count(open_ch) != stripped.count(close_ch):
                    errors.append(f"Unbalanced '{open_ch}{close_ch}' brackets in {js_edit.path}.")
                    break

        return errors, warnings
