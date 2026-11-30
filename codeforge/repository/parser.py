"""Incremental structural Python AST parser with syntax-error fallback."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ParsedSymbol:
    """Extracted function, method, or class definition."""

    name: str
    qualname: str
    kind: str  # "class" | "function" | "async_function" | "method"
    start_line: int
    end_line: int
    signature: str
    docstring: str
    complexity: int
    calls: tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedImport:
    """Extracted import reference."""

    module: str
    names: tuple[str, ...]
    line: int


@dataclass
class ParsedFile:
    """Structural representation of a single Python source file."""

    rel_path: str
    parse_ok: bool
    symbols: list[ParsedSymbol] = field(default_factory=list)
    imports: list[ParsedImport] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)


class PythonASTParser:
    """Parses Python files into symbols, signatures, calls, and imports."""

    _DEF_FALLBACK_RE = re.compile(r"^(\s*)(async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
    _IMPORT_FALLBACK_RE = re.compile(r"^\s*(?:from\s+([A-Za-z0-9_\.]+)\s+import|import\s+([A-Za-z0-9_\.]+))")

    def parse(self, rel_path: str, source: str) -> ParsedFile:
        """Extract symbols and edges using ast, falling back to regex on syntax errors."""
        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError:
            return self._fallback_parse(rel_path, source)

        symbols: list[ParsedSymbol] = []
        imports: list[ParsedImport] = []
        file_calls: list[str] = []

        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(ParsedImport(module=alias.name, names=(alias.asname or alias.name,), line=node.lineno))
            elif isinstance(node, ast.ImportFrom):
                mod = ("." * node.level) + (node.module or "")
                names = tuple(alias.name for alias in node.names)
                imports.append(ParsedImport(module=mod, names=names, line=node.lineno))
            elif isinstance(node, ast.ClassDef):
                cls_doc = ast.get_docstring(node) or ""
                bases = [self._unparse(b) for b in node.bases]
                sig = f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
                cls_calls = self._collect_calls(node)
                symbols.append(
                    ParsedSymbol(
                        name=node.name,
                        qualname=node.name,
                        kind="class",
                        start_line=node.lineno,
                        end_line=getattr(node, "end_lineno", node.lineno),
                        signature=sig,
                        docstring=cls_doc.splitlines()[0][:160] if cls_doc else "",
                        complexity=1,
                        calls=tuple(cls_calls),
                    )
                )
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append(self._extract_func(item, parent_class=node.name))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sym = self._extract_func(node, parent_class=None)
                symbols.append(sym)
                file_calls.extend(sym.calls)

        # Also catch top-level module calls outside functions
        for node in tree.body:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                file_calls.extend(self._collect_calls(node))

        return ParsedFile(
            rel_path=rel_path,
            parse_ok=True,
            symbols=symbols,
            imports=imports,
            calls=sorted(set(file_calls)),
        )

    def _extract_func(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef, parent_class: str | None
    ) -> ParsedSymbol:
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        args_str = self._unparse(node.args)
        ret = f" -> {self._unparse(node.returns)}" if node.returns else ""
        sig = f"{prefix} {node.name}({args_str}){ret}"
        doc = ast.get_docstring(node) or ""
        calls = self._collect_calls(node)
        kind = "method" if parent_class else ("async_function" if isinstance(node, ast.AsyncFunctionDef) else "function")
        qualname = f"{parent_class}.{node.name}" if parent_class else node.name
        return ParsedSymbol(
            name=node.name,
            qualname=qualname,
            kind=kind,
            start_line=node.lineno,
            end_line=getattr(node, "end_lineno", node.lineno),
            signature=sig,
            docstring=doc.splitlines()[0][:160] if doc else "",
            complexity=self._cyclomatic_complexity(node),
            calls=tuple(calls),
        )

    @staticmethod
    def _collect_calls(node: ast.AST) -> list[str]:
        calls: set[str] = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name):
                    calls.add(child.func.id)
                elif isinstance(child.func, ast.Attribute):
                    calls.add(child.func.attr)
        return sorted(calls)

    @staticmethod
    def _cyclomatic_complexity(node: ast.AST) -> int:
        branches = 1
        for child in ast.walk(node):
            if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp, ast.With, ast.AsyncWith)):
                branches += 1
            elif isinstance(child, ast.BoolOp):
                branches += max(1, len(child.values) - 1)
        return branches

    @staticmethod
    def _unparse(node: ast.AST) -> str:
        try:
            return ast.unparse(node)
        except Exception:
            return "..."

    def _fallback_parse(self, rel_path: str, source: str) -> ParsedFile:
        symbols: list[ParsedSymbol] = []
        imports: list[ParsedImport] = []
        for idx, line in enumerate(source.splitlines(), start=1):
            m_imp = self._IMPORT_FALLBACK_RE.match(line)
            if m_imp:
                mod = m_imp.group(1) or m_imp.group(2) or ""
                imports.append(ParsedImport(module=mod, names=(), line=idx))
                continue
            m_def = self._DEF_FALLBACK_RE.match(line)
            if m_def:
                indent, kw, name = m_def.groups()
                kind = "class" if kw == "class" else ("method" if indent else "function")
                symbols.append(
                    ParsedSymbol(
                        name=name,
                        qualname=name,
                        kind=kind,
                        start_line=idx,
                        end_line=idx,
                        signature=line.strip().rstrip(":"),
                        docstring="",
                        complexity=1,
                    )
                )
        return ParsedFile(rel_path=rel_path, parse_ok=False, symbols=symbols, imports=imports)
