"""Compact centrality-ranked repository map builder for global structural awareness."""

from __future__ import annotations

from codeforge.repository.retriever import estimate_tokens
from codeforge.repository.store import RepositoryGraphStore


class RepoMapBuilder:
    """Builds a token-bounded architectural map ranked by dependency-graph centrality."""

    def __init__(self, store: RepositoryGraphStore) -> None:
        self.store = store

    def build(self, max_tokens: int = 450, include_tests: bool = False) -> str:
        """Render the highest-centrality modules and their top symbol signatures."""
        files = self.store.list_files()
        if not files:
            return ""

        scores: dict[str, float] = {}
        for row in files:
            path = str(row["path"])
            if not include_tests and row["is_test"]:
                continue
            neighbors = self.store.get_neighbors(path)
            in_deg = sum(1 for e in neighbors if e["dst_file"] == path)
            out_deg = sum(1 for e in neighbors if e["src_file"] == path)
            scores[path] = 1.0 + (2.0 * in_deg) + (0.8 * out_deg)

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        lines: list[str] = ["# REPO MAP (centrality-ranked)"]
        used = estimate_tokens(lines[0])

        for path, _score in ranked:
            syms = self.store.get_file_symbols(path)
            if not syms:
                entry = f"- {path}"
            else:
                sigs = "; ".join(str(s["signature"]) for s in syms[:4])
                more = f" (+{len(syms) - 4} more)" if len(syms) > 4 else ""
                entry = f"- {path}: {sigs}{more}"

            toks = estimate_tokens(entry)
            if used + toks > max_tokens:
                break
            lines.append(entry)
            used += toks

        return "\n".join(lines) if len(lines) > 1 else ""
