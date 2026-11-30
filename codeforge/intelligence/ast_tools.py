"""Zero-token deterministic AST and token-level code transformation tools."""

from __future__ import annotations

import ast
import io
import keyword
import tokenize
from pathlib import Path
from typing import Any

from codeforge.core.state import FileEdit
from codeforge.repository.scanner import RepositoryScanner


class DeterministicToolbox:
    """Solves well-defined mechanical edits via AST/tokenize with zero LLM inference cost."""

    def __init__(self, scanner: RepositoryScanner | None = None) -> None:
        self.scanner = scanner or RepositoryScanner()

    def execute(self, workspace_root: Path, action: dict[str, Any]) -> list[FileEdit]:
        """Dispatch a deterministic action and return resulting FileEdit mutations."""
        kind = action.get("action")
        if kind == "rename_symbol":
            return self.rename_symbol(
                workspace_root=workspace_root,
                old_name=str(action["old_name"]),
                new_name=str(action["new_name"]),
                target_files=list(action.get("target_files") or []),
            )
        if kind == "remove_unused_imports":
            return self.remove_unused_imports(
                workspace_root=workspace_root,
                target_files=list(action.get("target_files") or []),
            )
        raise ValueError(f"Unsupported deterministic action: {kind!r}")

    def rename_symbol(
        self,
        workspace_root: Path,
        old_name: str,
        new_name: str,
        target_files: list[str] | None = None,
    ) -> list[FileEdit]:
        """Safely rename Python identifier tokens without touching strings or comments."""
        if not old_name.isidentifier() or not new_name.isidentifier():
            raise ValueError(f"Invalid Python identifier rename: {old_name!r} -> {new_name!r}")
        if keyword.iskeyword(new_name):
            raise ValueError(f"Target name cannot be a Python keyword: {new_name!r}")
        if old_name == new_name:
            return []

        candidates = self._select_files(workspace_root, target_files)
        edits: list[FileEdit] = []
        for rel_path, abs_path in candidates:
            source = abs_path.read_text(encoding="utf-8", errors="replace")
            updated = self._rename_tokens_in_source(source, old_name, new_name)
            if updated != source:
                edits.append(
                    FileEdit(
                        path=rel_path,
                        new_content=updated,
                        rationale=f"Deterministic AST/token rename {old_name} -> {new_name}",
                    )
                )
        return edits

    def remove_unused_imports(
        self, workspace_root: Path, target_files: list[str] | None = None
    ) -> list[FileEdit]:
        """Remove unreferenced top-level Python imports while preserving __all__ and # noqa."""
        candidates = self._select_files(workspace_root, target_files)
        edits: list[FileEdit] = []
        for rel_path, abs_path in candidates:
            source = abs_path.read_text(encoding="utf-8", errors="replace")
            updated = self._prune_unused_imports_in_source(source)
            if updated != source:
                edits.append(
                    FileEdit(
                        path=rel_path,
                        new_content=updated,
                        rationale="Deterministic AST removal of unused imports",
                    )
                )
        return edits

    def _select_files(
        self, workspace_root: Path, target_files: list[str] | None
    ) -> list[tuple[str, Path]]:
        scanned = self.scanner.scan(workspace_root)
        if target_files:
            wanted = {p.replace("\\", "/") for p in target_files}
            return [(sf.rel_path, sf.abs_path) for sf in scanned if sf.rel_path in wanted]
        return [(sf.rel_path, sf.abs_path) for sf in scanned]

    @staticmethod
    def _rename_tokens_in_source(source: str, old_name: str, new_name: str) -> str:
        # Collect exact token coordinates so whitespace/comments/formatting remain identical
        replacements: list[tuple[tuple[int, int], tuple[int, int]]] = []
        reader = io.StringIO(source).readline
        try:
            tokens = list(tokenize.generate_tokens(reader))
        except tokenize.TokenError:
            return source

        for tok in tokens:
            if tok.type == tokenize.NAME and tok.string == old_name:
                replacements.append((tok.start, tok.end))

        if not replacements:
            return source

        lines = source.splitlines(keepends=True)
        # Apply replacements from bottom-right to top-left so line/col offsets stay valid
        for (s_line, s_col), (e_line, e_col) in reversed(replacements):
            if s_line != e_line:
                continue
            idx = s_line - 1
            line = lines[idx]
            lines[idx] = line[:s_col] + new_name + line[e_col:]
        return "".join(lines)

    @staticmethod
    def _prune_unused_imports_in_source(source: str) -> str:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return source

        # Gather all loaded/referenced names excluding the top-level import nodes themselves
        import_nodes: list[ast.Import | ast.ImportFrom] = []
        used_names: set[str] = set()
        exported_names: set[str] = set()

        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                import_nodes.append(node)
                continue
            if (
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
                and isinstance(node.value, (ast.List, ast.Tuple, ast.Set))
            ):
                for elt in node.value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        exported_names.add(elt.value)
            for child in ast.walk(node):
                if isinstance(child, ast.Name):
                    used_names.add(child.id)
                elif isinstance(child, ast.Attribute):
                    # Capture root name for `pkg.sub.fn`
                    cur: ast.AST = child
                    while isinstance(cur, ast.Attribute):
                        cur = cur.value
                    if isinstance(cur, ast.Name):
                        used_names.add(cur.id)

        used_names |= exported_names
        lines = source.splitlines(keepends=True)
        lines_to_drop: set[int] = set()

        for imp in import_nodes:
            # Never remove `from __future__ import ...` or star imports or single-line # noqa
            start_ln = imp.lineno
            end_ln = getattr(imp, "end_lineno", imp.lineno)
            if isinstance(imp, ast.ImportFrom) and imp.module == "__future__":
                continue
            if any(alias.name == "*" for alias in imp.names):
                continue
            if any("noqa" in lines[ln - 1].lower() for ln in range(start_ln, end_ln + 1)):
                continue

            bound = []
            for alias in imp.names:
                bound_name = (alias.asname or alias.name).split(".")[0]
                bound.append((alias, bound_name))

            if all(bname not in used_names for _, bname in bound):
                for ln in range(start_ln, end_ln + 1):
                    lines_to_drop.add(ln)

        if not lines_to_drop:
            return source
        kept = [ln for idx, ln in enumerate(lines, start=1) if idx not in lines_to_drop]
        return "".join(kept)
