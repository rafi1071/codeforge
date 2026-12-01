"""Safe file path validation, resilient hunk/JSON edit parsing, and transactional patch application."""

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
    r"<<<PATCH:\s*([^\n>]+?)\s*>>>\s*<<<SEARCH>>>\r?\n(.*?)\r?\n<<<REPLACE>>>\r?\n(.*?)\r?\n<<<END_PATCH>>>",
    re.DOTALL,
)
_REASONING_RE = re.compile(
    r"(?:<<<REASONING>>>\s*(.*?)\s*<<<END_REASONING>>>|^REASONING:\s*(.+)$)",
    re.DOTALL | re.MULTILINE,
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


def extract_reasoning_text(raw_text: str) -> str:
    """Extract concise reasoning trace from JSON or <<<REASONING>>> blocks."""
    m = _REASONING_RE.search(raw_text)
    if m:
        return (m.group(1) or m.group(2) or "").strip()
    json_str = raw_text.strip()
    m_json = _JSON_BLOCK_RE.search(raw_text)
    if m_json:
        json_str = m_json.group(1)
    if json_str.startswith("{"):
        try:
            data = json.loads(json_str)
            if isinstance(data, dict) and "reasoning" in data:
                return str(data["reasoning"])
        except Exception:
            pass
    return ""


def _apply_search_replace_resilient(current: str, search_txt: str, replace_txt: str, rel_norm: str) -> str:
    """Apply search/replace with exact, normalized-line-ending, and unique stripped-line fallback."""
    norm_cur = current.replace("\r\n", "\n")
    norm_search = search_txt.replace("\r\n", "\n")
    norm_replace = replace_txt.replace("\r\n", "\n")

    if norm_search in norm_cur:
        return norm_cur.replace(norm_search, norm_replace, 1)

    # Fallback 1: ignore trailing spaces on each line
    cur_lines = norm_cur.splitlines()
    search_lines = norm_search.splitlines()
    if not search_lines:
        raise ValueError(f"Empty search block for {rel_norm}")

    rstripped_cur = [ln.rstrip() for ln in cur_lines]
    rstripped_search = [ln.rstrip() for ln in search_lines]
    matches = _find_subsequence_indices(rstripped_cur, rstripped_search)
    if len(matches) == 1:
        idx = matches[0]
        updated = cur_lines[:idx] + norm_replace.splitlines() + cur_lines[idx + len(search_lines) :]
        suffix = "\n" if norm_cur.endswith("\n") else ""
        return "\n".join(updated) + suffix

    # Fallback 2: ignore leading+trailing whitespace when unique match exists (helps small models)
    stripped_cur = [ln.strip() for ln in cur_lines]
    stripped_search = [ln.strip() for ln in search_lines]
    if any(stripped_search):
        fuzzy_matches = _find_subsequence_indices(stripped_cur, stripped_search)
        if len(fuzzy_matches) == 1:
            idx = fuzzy_matches[0]
            # Preserve base indentation from first matched line if replace starts unindented
            orig_indent = len(cur_lines[idx]) - len(cur_lines[idx].lstrip())
            rep_lines = norm_replace.splitlines()
            if orig_indent > 0 and rep_lines and not rep_lines[0].startswith((" ", "\t")):
                pad = cur_lines[idx][:orig_indent]
                rep_lines = [pad + ln if ln else ln for ln in rep_lines]
            updated = cur_lines[:idx] + rep_lines + cur_lines[idx + len(search_lines) :]
            suffix = "\n" if norm_cur.endswith("\n") else ""
            return "\n".join(updated) + suffix

    raise ValueError(f"Search block not found in {rel_norm}")


def _find_subsequence_indices(haystack: list[str], needle: list[str]) -> list[int]:
    n, m = len(haystack), len(needle)
    if m == 0 or m > n:
        return []
    return [i for i in range(n - m + 1) if haystack[i : i + m] == needle]


def parse_model_edits(raw_text: str, workspace_root: Path) -> list[FileEdit]:
    """Parse surgical <<<PATCH>>> hunks, JSON (search/replace or new_content), or <<<FILE>>> edits."""
    edits: list[FileEdit] = []
    file_buffers: dict[str, str] = {}

    def _read_buf(rel_norm: str) -> str:
        target = validate_rel_path(workspace_root, rel_norm)
        if rel_norm not in file_buffers:
            file_buffers[rel_norm] = (
                target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
            )
        return file_buffers[rel_norm]

    # 1. Try surgical <<<PATCH>>> search/replace blocks first (lowest output token cost)
    sr_matches = _SEARCH_REPLACE_RE.findall(raw_text)
    if sr_matches:
        for rel, search_txt, replace_txt in sr_matches:
            rel_norm = rel.strip().replace("\\", "/")
            current = _read_buf(rel_norm)
            file_buffers[rel_norm] = _apply_search_replace_resilient(
                current, search_txt, replace_txt, rel_norm
            )
        return [FileEdit(path=p, new_content=c, rationale="surgical_patch") for p, c in file_buffers.items()]

    # 2. Try JSON payload (either raw or fenced; supports both `new_content` and `search`/`replace`)
    json_str = raw_text.strip()
    m_json = _JSON_BLOCK_RE.search(raw_text)
    if m_json:
        json_str = m_json.group(1)
    if json_str.startswith("{"):
        try:
            data = json.loads(json_str)
            if isinstance(data, dict) and isinstance(data.get("edits"), list):
                for item in data["edits"]:
                    if not isinstance(item, dict) or "path" not in item:
                        continue
                    rel_norm = str(item["path"]).replace("\\", "/")
                    rationale = str(item.get("rationale", ""))
                    if "search" in item and "replace" in item:
                        current = _read_buf(rel_norm)
                        file_buffers[rel_norm] = _apply_search_replace_resilient(
                            current, str(item["search"]), str(item["replace"]), rel_norm
                        )
                    elif "new_content" in item:
                        validate_rel_path(workspace_root, rel_norm)
                        file_buffers[rel_norm] = str(item["new_content"])
                        edits.append(
                            FileEdit(
                                path=rel_norm,
                                new_content=file_buffers[rel_norm],
                                rationale=rationale,
                            )
                        )
                if file_buffers:
                    if edits and len(edits) == len(file_buffers):
                        return edits
                    return [FileEdit(path=p, new_content=c, rationale="json_edit") for p, c in file_buffers.items()]
        except json.JSONDecodeError:
            pass

    # 3. Try full-file blocks
    for rel, content in _FILE_BLOCK_RE.findall(raw_text):
        rel_norm = rel.strip().replace("\\", "/")
        validate_rel_path(workspace_root, rel_norm)
        edits.append(FileEdit(path=rel_norm, new_content=content))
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
