"""Safe file path validation, resilient hunk/JSON edit parsing, and transactional patch application."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from codeforge.core.state import FileEdit

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_FILE_BLOCK_RE = re.compile(
    r"<<<FILE:?\s*([^\n>]+?)\s*>>>\r?\n(.*?)\r?\n?<<<END_FILE>>>",
    re.DOTALL,
)
_SEARCH_REPLACE_RE = re.compile(
    r"<{2,3}\s*PATCH:?\s*([^\n>]+?)\s*>{1,3}\s*<{2,3}\s*SEARCH\s*>{0,3}\r?\n(.*?)\r?\n(?:<{2,3}\s*REPLACE\s*>{0,3}|={5,})\r?\n(.*?)(?:\r?\n(?:<{2,3}\s*END_PATCH\s*>{0,3}|>{5,})|$)",
    re.DOTALL,
)
_MARKDOWN_PY_RE = re.compile(
    r"(?:(?:#\s*FILE:\s*|File:\s*|`|\*\*)([^\n`*]+?\.py)(?:`|\*\*|\s*\([^\n]*\))?\s*\r?\n)?```(?:python|py)?\s*\r?\n(.*?)\r?\n```",
    re.DOTALL | re.IGNORECASE,
)
_FIRST_LINE_PATH_RE = re.compile(r"^\s*#\s*(?:FILE:\s*)?([A-Za-z0-9_./\\-]+\.py)\b", re.IGNORECASE)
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


def _merge_markdown_snippet(current: str, snippet: str) -> str:
    """Replace matching top-level AST symbol when snippet is partial, otherwise replace full file."""
    if not current.strip():
        return snippet
    try:
        cur_tree = ast.parse(current)
        snip_tree = ast.parse(snippet)
    except SyntaxError:
        return snippet

    cur_defs = {
        n.name: n
        for n in cur_tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    snip_defs = [
        n
        for n in snip_tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    # Only splice when snippet has a subset of top-level definitions and lacks module imports/other defs
    has_imports = any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in snip_tree.body)
    if (
        not has_imports
        and len(snip_defs) == 1
        and snip_defs[0].name in cur_defs
        and len(cur_defs) > 1
    ):
        target_node = cur_defs[snip_defs[0].name]
        cur_lines = current.splitlines()
        s_ln = target_node.lineno - 1
        e_ln = getattr(target_node, "end_lineno", target_node.lineno)
        updated = cur_lines[:s_ln] + snippet.rstrip().splitlines() + cur_lines[e_ln:]
        return "\n".join(updated) + ("\n" if current.endswith("\n") else "")
    return snippet


def parse_model_edits(
    raw_text: str,
    workspace_root: Path,
    default_targets: list[str] | None = None,
) -> list[FileEdit]:
    """Parse <<<PATCH>>> hunks, JSON, <<<FILE>>>, or markdown ```python blocks safely."""
    edits: list[FileEdit] = []
    file_buffers: dict[str, str] = {}

    def _read_buf(rel_norm: str) -> str:
        target = validate_rel_path(workspace_root, rel_norm)
        if rel_norm not in file_buffers:
            file_buffers[rel_norm] = (
                target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
            )
        return file_buffers[rel_norm]

    # 1. Try surgical <<<PATCH>>> search/replace blocks and/or <<<FILE>>> blocks
    sr_matches = _SEARCH_REPLACE_RE.findall(raw_text)
    if sr_matches:
        for rel, search_txt, replace_txt in sr_matches:
            rel_norm = rel.strip().replace("\\", "/")
            current = _read_buf(rel_norm)
            file_buffers[rel_norm] = _apply_search_replace_resilient(
                current, search_txt, replace_txt, rel_norm
            )

    file_matches = _FILE_BLOCK_RE.findall(raw_text)
    if file_matches:
        for rel, content in file_matches:
            rel_norm = rel.strip().replace("\\", "/")
            validate_rel_path(workspace_root, rel_norm)
            file_buffers[rel_norm] = content

    if file_buffers:
        return [FileEdit(path=p, new_content=c, rationale="patch_or_file") for p, c in file_buffers.items()]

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

    # 3. Try full-file blocks (already handled in step 1, kept for compatibility)
    if edits:
        return edits

    # 4. Fallback: standard markdown ```python code block (helps small models that ignore custom tags)
    md_matches = _MARKDOWN_PY_RE.findall(raw_text)
    if md_matches:
        for explicit_path, snippet in md_matches:
            inferred = explicit_path.strip()
            if not inferred:
                first_line = snippet.lstrip().splitlines()[0] if snippet.strip() else ""
                m_first = _FIRST_LINE_PATH_RE.match(first_line)
                if m_first:
                    inferred = m_first.group(1)
                    snippet = "\n".join(snippet.lstrip().splitlines()[1:])
            rel_norm = inferred.strip().replace("\\", "/") if inferred else (
                default_targets[0].replace("\\", "/") if default_targets and len(default_targets) == 1 else ""
            )
            if not rel_norm:
                continue
            current = _read_buf(rel_norm)
            file_buffers[rel_norm] = _merge_markdown_snippet(current, snippet.strip() + "\n")
        if file_buffers:
            return [FileEdit(path=p, new_content=c, rationale="markdown_python") for p, c in file_buffers.items()]

    return edits


def parse_context_requests(raw_text: str, workspace_root: Path) -> list[str]:
    """Parse optional <<<NEED_CONTEXT: rel/path.py>>> or JSON need_context requests safely."""
    raw_candidates: list[str] = list(re.findall(r"<<<NEED_CONTEXT:\s*([^\n>]+?)\s*>>>", raw_text))
    json_str = raw_text.strip()
    m_json = _JSON_BLOCK_RE.search(raw_text)
    if m_json:
        json_str = m_json.group(1)
    if json_str.startswith("{"):
        try:
            obj = json.loads(json_str)
            if isinstance(obj, dict) and isinstance(obj.get("need_context"), list):
                raw_candidates.extend(str(item) for item in obj["need_context"])
        except json.JSONDecodeError:
            pass

    requested: list[str] = []
    seen: set[str] = set()
    for raw_path in raw_candidates:
        norm = raw_path.strip().replace("\\", "/")
        try:
            validate_rel_path(workspace_root, norm)
        except ValueError:
            continue
        if norm not in seen:
            seen.add(norm)
            requested.append(norm)
    return requested


def apply_edits_to_dir(root: Path, edits: list[FileEdit]) -> list[Path]:
    """Write validated edits to root directory and return written absolute paths."""
    written: list[Path] = []
    for edit in edits:
        target = validate_rel_path(root, edit.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(edit.new_content, encoding="utf-8")
        written.append(target)
    return written
