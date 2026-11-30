"""Persistent SQLite + FTS5 structural repository graph."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from codeforge.repository.parser import ParsedFile, PythonASTParser
from codeforge.repository.scanner import RepositoryScanner, ScannedFile


@dataclass(frozen=True)
class IndexStats:
    """Summary of an incremental repository indexing pass."""

    total_files: int
    reindexed_files: int
    removed_files: int
    total_symbols: int
    total_edges: int
    elapsed_ms: float


class RepositoryGraphStore:
    """Stores repository files, AST symbols, dependency edges, and FTS5 index in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        try:
            self._init_schema()
        except Exception:
            self._conn.close()
            raise

    def __enter__(self) -> RepositoryGraphStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;

            CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                line_count INTEGER NOT NULL,
                is_test INTEGER NOT NULL,
                language TEXT NOT NULL,
                parse_ok INTEGER NOT NULL,
                indexed_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS symbols (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                name TEXT NOT NULL,
                qualname TEXT NOT NULL,
                kind TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                signature TEXT NOT NULL,
                docstring TEXT NOT NULL,
                complexity INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
            CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(file_path);

            CREATE TABLE IF NOT EXISTS edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                src_file TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                src_symbol TEXT NOT NULL,
                dst_file TEXT NOT NULL,
                dst_symbol TEXT NOT NULL,
                edge_type TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_file);
            CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_file, dst_symbol);

            CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
                path,
                symbols_text,
                content,
                tokenize='unicode61 tokenchars _'
            );
            """
        )
        self._conn.commit()

    def index_workspace(
        self,
        workspace_root: Path,
        scanner: RepositoryScanner | None = None,
        parser: PythonASTParser | None = None,
    ) -> IndexStats:
        """Incrementally index workspace files, parsing only changed or new files."""
        t0 = time.perf_counter()
        scanner = scanner or RepositoryScanner()
        parser = parser or PythonASTParser()

        scanned = scanner.scan(workspace_root)
        scanned_map: dict[str, ScannedFile] = {f.rel_path: f for f in scanned}
        existing_hashes = {
            row["path"]: row["sha256"]
            for row in self._conn.execute("SELECT path, sha256 FROM files")
        }

        removed = sorted(set(existing_hashes) - set(scanned_map))
        changed = [
            sf for sf in scanned if existing_hashes.get(sf.rel_path) != sf.sha256
        ]

        module_index = self._build_module_index(list(scanned_map))

        with self._conn:
            for path in removed:
                self._conn.execute("DELETE FROM files WHERE path = ?", (path,))
                self._conn.execute("DELETE FROM files_fts WHERE path = ?", (path,))

            parsed_changed: list[tuple[ScannedFile, ParsedFile, str]] = []
            for sf in changed:
                text = sf.abs_path.read_text(encoding="utf-8", errors="replace")
                pf = parser.parse(sf.rel_path, text)
                parsed_changed.append((sf, pf, text))

            for sf, pf, text in parsed_changed:
                self._conn.execute("DELETE FROM files WHERE path = ?", (sf.rel_path,))
                self._conn.execute("DELETE FROM files_fts WHERE path = ?", (sf.rel_path,))
                self._conn.execute(
                    """
                    INSERT INTO files (path, sha256, size_bytes, line_count, is_test, language, parse_ok, indexed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sf.rel_path,
                        sf.sha256,
                        sf.size_bytes,
                        sf.line_count,
                        1 if sf.is_test else 0,
                        sf.language,
                        1 if pf.parse_ok else 0,
                        time.time(),
                    ),
                )
                for sym in pf.symbols:
                    self._conn.execute(
                        """
                        INSERT INTO symbols (file_path, name, qualname, kind, start_line, end_line, signature, docstring, complexity)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sf.rel_path,
                            sym.name,
                            sym.qualname,
                            sym.kind,
                            sym.start_line,
                            sym.end_line,
                            sym.signature,
                            sym.docstring,
                            sym.complexity,
                        ),
                    )
                symbols_text = " ".join(
                    f"{s.name} {s.qualname} {s.signature} {s.docstring}" for s in pf.symbols
                )
                self._conn.execute(
                    "INSERT INTO files_fts (path, symbols_text, content) VALUES (?, ?, ?)",
                    (sf.rel_path, symbols_text, text),
                )

            # Rebuild edges when any file changed or removed so cross-file symbol targets stay exact
            if changed or removed:
                self._rebuild_edges(workspace_root, scanned, parser, module_index)

        total_symbols = self._conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0]
        total_edges = self._conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return IndexStats(
            total_files=len(scanned),
            reindexed_files=len(changed),
            removed_files=len(removed),
            total_symbols=int(total_symbols),
            total_edges=int(total_edges),
            elapsed_ms=round(elapsed_ms, 2),
        )

    def _rebuild_edges(
        self,
        workspace_root: Path,
        scanned: list[ScannedFile],
        parser: PythonASTParser,
        module_index: dict[str, str],
    ) -> None:
        self._conn.execute("DELETE FROM edges")
        symbol_defs: dict[str, list[str]] = {}
        for row in self._conn.execute("SELECT file_path, name FROM symbols"):
            symbol_defs.setdefault(row["name"], []).append(row["file_path"])

        for sf in scanned:
            text = sf.abs_path.read_text(encoding="utf-8", errors="replace")
            pf = parser.parse(sf.rel_path, text)
            edge_type_base = "tests" if sf.is_test else "imports"

            imported_files: set[str] = set()
            for imp in pf.imports:
                target = self._resolve_import(sf.rel_path, imp.module, module_index)
                if target and target != sf.rel_path:
                    imported_files.add(target)
                    for name in imp.names or ("*",):
                        self._conn.execute(
                            "INSERT INTO edges (src_file, src_symbol, dst_file, dst_symbol, edge_type) VALUES (?, ?, ?, ?, ?)",
                            (sf.rel_path, "<module>", target, name, edge_type_base),
                        )

            for sym in pf.symbols:
                for call in sym.calls:
                    targets = symbol_defs.get(call, [])
                    # Prefer symbols defined in imported files, otherwise unambiguous single-file matches
                    preferred = [t for t in targets if t in imported_files] or (
                        targets if len(targets) == 1 else []
                    )
                    for dst_file in preferred:
                        if dst_file != sf.rel_path:
                            etype = "tests" if sf.is_test else "calls"
                            self._conn.execute(
                                "INSERT INTO edges (src_file, src_symbol, dst_file, dst_symbol, edge_type) VALUES (?, ?, ?, ?, ?)",
                                (sf.rel_path, sym.qualname, dst_file, call, etype),
                            )

    @staticmethod
    def _build_module_index(rel_paths: list[str]) -> dict[str, str]:
        index: dict[str, str] = {}
        for rel in rel_paths:
            if not rel.endswith(".py"):
                continue
            mod = rel[:-3].replace("/", ".")
            index[mod] = rel
            if mod.endswith(".__init__"):
                index[mod[: -len(".__init__")]] = rel
        return index

    @staticmethod
    def _resolve_import(src_rel: str, imp_module: str, module_index: dict[str, str]) -> str | None:
        if not imp_module:
            return None
        if imp_module.startswith("."):
            dots = len(imp_module) - len(imp_module.lstrip("."))
            rest = imp_module.lstrip(".")
            parts = src_rel.split("/")[:-1]
            up = max(0, dots - 1)
            base_parts = parts[: len(parts) - up] if up <= len(parts) else []
            candidate_mod = ".".join(base_parts + ([rest] if rest else []))
            return module_index.get(candidate_mod)
        if imp_module in module_index:
            return module_index[imp_module]
        # Try stripping trailing symbol when `from pkg.mod import submod`
        parts = imp_module.split(".")
        while len(parts) > 1:
            parts.pop()
            joined = ".".join(parts)
            if joined in module_index:
                return module_index[joined]
        return None

    def list_files(self) -> list[dict[str, object]]:
        """Return all indexed file metadata rows sorted by path."""
        rows = self._conn.execute(
            "SELECT path, size_bytes, line_count, is_test, parse_ok FROM files ORDER BY path"
        ).fetchall()
        return [dict(r) for r in rows]

    def find_symbols(self, names: list[str]) -> list[dict[str, object]]:
        """Find symbols matching any exact or case-insensitive name."""
        if not names:
            return []
        placeholders = ",".join("?" for _ in names)
        lowered = [n.lower() for n in names]
        rows = self._conn.execute(
            f"""
            SELECT file_path, name, qualname, kind, start_line, end_line, signature, docstring, complexity
            FROM symbols
            WHERE lower(name) IN ({placeholders}) OR lower(qualname) IN ({placeholders})
            ORDER BY file_path, start_line
            """,
            lowered + lowered,
        ).fetchall()
        return [dict(r) for r in rows]

    def get_file_symbols(self, rel_path: str) -> list[dict[str, object]]:
        """Return all AST symbols belonging to a file."""
        rows = self._conn.execute(
            """
            SELECT file_path, name, qualname, kind, start_line, end_line, signature, docstring, complexity
            FROM symbols WHERE file_path = ? ORDER BY start_line
            """,
            (rel_path,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_neighbors(self, rel_path: str) -> list[dict[str, object]]:
        """Return outgoing and incoming dependency/test edges for a file."""
        rows = self._conn.execute(
            """
            SELECT src_file, src_symbol, dst_file, dst_symbol, edge_type
            FROM edges
            WHERE src_file = ? OR dst_file = ?
            """,
            (rel_path, rel_path),
        ).fetchall()
        return [dict(r) for r in rows]

    def search_fts(self, keywords: list[str], limit: int = 12) -> list[dict[str, object]]:
        """Run FTS5 BM25 keyword search over indexed paths, symbols, and file contents."""
        clean = [kw.replace('"', "") for kw in keywords if kw.strip()]
        if not clean:
            return []
        query = " OR ".join(f'"{k}"' for k in clean[:12])
        try:
            rows = self._conn.execute(
                """
                SELECT path, bm25(files_fts, 2.0, 1.5, 1.0) AS rank
                FROM files_fts
                WHERE files_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (query, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.OperationalError:
            return []

    def summary_stats(self) -> dict[str, int]:
        """Return aggregate repository complexity metrics for routing features."""
        files = self._conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        tests = self._conn.execute("SELECT COUNT(*) FROM files WHERE is_test = 1").fetchone()[0]
        symbols = self._conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0]
        edges = self._conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        return {
            "files": int(files),
            "test_files": int(tests),
            "symbols": int(symbols),
            "edges": int(edges),
        }
