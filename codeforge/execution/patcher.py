"""Safe file path validation, model output edit parsing, and transactional patch application."""

from __future__ import annotations

import json
import re
from pathlib import Path

from codeforge.core.state import FileEdit

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_FILE_BLOCK_RE = re.compile(
    r"<<<FILE:\s*([^\n>]+?)\s*>>>\n(.*?)<<<END_FILE>>>",
    re.DOTALL,
)
_SEARCH_REPLACE_RE = re.compile(
    r"<<<PATCH:\s*([^\n>]+?)\s*>>>\s*<<<SEARCH>>>\n(.*?)\n<<<REPLACE>>>\n(.*?)\n<<<END_PATCH>>>",
    re.DOTALL,
)


def validate_rel_path(root: Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside root, rejecting path traversal or absolute escapes."""
    clean = rel_path.strip().replace("\\", "/")
    if not clean or clean.startswith("/") or ":" in clean.split("/")[0]:
        raise ValueError(f"Unsafe or absolute edit path rejected: {rel_path!r}")
    root_resolved = root.resolve()
    target = (root_resolved / clean).resolve()
    if root_resolved != target and root_resolved not in target.parents:
        raise ValueError(f"Path traversal rejected: {rel_path!r}")
    return target


def parse_model_edits(raw_text: str, workspace_root: Path) -> list[FileEdit]:
    """Parse structured JSON, <<<FILE>>>, or <<<PATCH>>> edits from a model response."""
    edits: list[FileEdit] = []

    # 1. Try JSON payload (either raw or fenced)
    json_str = raw_text.strip()
    m_json = _JSON_BLOCK_RE.search(raw_text)
    if m_json:
        json_str = m_json.group(1)
    if json_str.startswith("{"):
        try:
            data = json.loads(json_str)
            if isinstance(data, dict) and isinstance(data.get("edits"), list):
                for item in data["edits"]:
                    if isinstance(item, dict) and "path" in item and "new_content" in item:
                        edits.append(
                            FileEdit(
                                path=str(item["path"]).replace("\\", "/"),
                                new_content=str(item["new_content"]),
                                rationale=str(item.get("rationale", "")),
                            )
                        )
                if edits:
                    return edits
        except json.JSONDecodeError:
            pass

    # 2. Try search/replace patch blocks against current workspace content
    sr_matches = _SEARCH_REPLACE_RE.findall(raw_text)
    if sr_matches:
        file_buffers: dict[str, str] = {}
        for rel, search_txt, replace_txt in sr_matches:
            rel_norm = rel.strip().replace("\\", "/")
            target = validate_rel_path(workspace_root, rel_norm)
            current = file_buffers.get(rel_norm)
            if current is None:
                current = target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
            if search_txt not in current:
                raise ValueError(f"Search block not found in {rel_norm}")
            file_buffers[rel_norm] = current.replace(search_txt, replace_txt, 1)
        return [FileEdit(path=p, new_content=c, rationale="search_replace") for p, c in file_buffers.items()]

    # 3. Try full-file blocks
    for rel, content in _FILE_BLOCK_RE.findall(raw_text):
        edits.append(FileEdit(path=rel.strip().replace("\\", "/"), new_content=content))
    return edits


def apply_edits_to_dir(root: Path, edits: list[FileEdit]) -> list[Path]:
    """Write validated edits to root directory and return written absolute paths."""
    written: list[Path] = []
    for edit in edits:
        target = validate_rel_path(root, edit.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(edit.new_content, encoding="utf-8")
        written.append(target)
    return written
