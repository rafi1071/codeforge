"""Package CODEFORGE into a tiny (~50 KB) zip bundle for Google Colab / Kaggle upload."""

from __future__ import annotations

import zipfile
from pathlib import Path

INCLUDE_PATHS = ("codeforge", "tests", "research", "docs", "notebooks", "pyproject.toml", "README.md")
SKIP_PARTS = frozenset({"__pycache__", ".codeforge", ".git", ".pytest_cache", "results_live"})


def create_cloud_bundle(repo_root: Path, output_zip: Path) -> Path:
    """Create a clean cloud-ready archive excluding caches, DBs, and build artifacts."""
    repo_root = repo_root.resolve()
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for entry in INCLUDE_PATHS:
            target = repo_root / entry
            if not target.exists():
                continue
            if target.is_file():
                zf.write(target, target.relative_to(repo_root).as_posix())
                continue
            for file_path in sorted(target.rglob("*")):
                if not file_path.is_file():
                    continue
                rel_parts = file_path.relative_to(repo_root).parts
                if any(part in SKIP_PARTS or part.endswith(".pyc") for part in rel_parts):
                    continue
                if file_path.suffix in {".db", ".db-wal", ".db-shm"}:
                    continue
                zf.write(file_path, file_path.relative_to(repo_root).as_posix())
    return output_zip


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = create_cloud_bundle(root, root / "dist" / "codeforge_cloud_bundle.zip")
    size_kb = round(out.stat().st_size / 1024.0, 1)
    print(f"Created {out} ({size_kb} KB)")
