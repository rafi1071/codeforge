"""Workspace scanner with ignore rules and SHA-256 change detection."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_IGNORE_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".codeforge",
        "node_modules",
        "dist",
        "build",
        ".eggs",
    }
)

SOURCE_EXTENSIONS = frozenset({".py"})


@dataclass(frozen=True)
class ScannedFile:
    """Metadata for a discovered source file."""

    rel_path: str
    abs_path: Path
    sha256: str
    size_bytes: int
    line_count: int
    is_test: bool
    language: str = "python"


class RepositoryScanner:
    """Discovers source files deterministically and computes content digests."""

    def __init__(self, ignore_dirs: frozenset[str] = DEFAULT_IGNORE_DIRS) -> None:
        self.ignore_dirs = ignore_dirs

    def scan(self, root: Path) -> list[ScannedFile]:
        """Walk root and return sorted list of tracked source files."""
        root = root.resolve()
        results: list[ScannedFile] = []

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames if d not in self.ignore_dirs and not d.endswith(".egg-info")
            )
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if fpath.suffix.lower() not in SOURCE_EXTENSIONS:
                    continue
                try:
                    raw = fpath.read_bytes()
                except OSError:
                    continue
                rel = fpath.relative_to(root).as_posix()
                digest = hashlib.sha256(raw).hexdigest()
                line_count = raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)
                results.append(
                    ScannedFile(
                        rel_path=rel,
                        abs_path=fpath,
                        sha256=digest,
                        size_bytes=len(raw),
                        line_count=line_count,
                        is_test=self._is_test_path(rel),
                    )
                )
        results.sort(key=lambda f: f.rel_path)
        return results

    @staticmethod
    def _is_test_path(rel_path: str) -> bool:
        parts = rel_path.split("/")
        name = parts[-1]
        return (
            "tests" in parts[:-1]
            or "test" in parts[:-1]
            or name.startswith("test_")
            or name.endswith("_test.py")
        )
