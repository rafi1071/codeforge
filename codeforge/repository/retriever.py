"""Three-way repository context retriever supporting controlled A/B/C experiments."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from codeforge.core.state import EditStrategy, ParsedTask
from codeforge.repository.store import RepositoryGraphStore


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimator (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass(frozen=True)
class RetrievedSlice:
    """Focused code snippet or full file supplied to a downstream solver."""

    path: str
    content: str
    start_line: int
    end_line: int
    relevance: float
    reason: str
    tokens: int


@dataclass
class RetrievalResult:
    """Measured retrieval outcome for prompt building and Experiment 1 telemetry."""

    strategy: str
    slices: list[RetrievedSlice] = field(default_factory=list)
    total_tokens: int = 0
    files_inspected: int = 0
    elapsed_ms: float = 0.0
    dependency_depth: int = 0

    def format_context(self) -> str:
        """Render retrieved slices cleanly for model consumption."""
        blocks = []
        for sl in self.slices:
            header = f"# FILE: {sl.path} (lines {sl.start_line}-{sl.end_line}; reason={sl.reason})"
            blocks.append(f"{header}\n{sl.content}")
        return "\n\n".join(blocks)


class RepositoryRetriever:
    """Compares Sequential (A), Keyword FTS5 (B), and Structural Graph (C) retrieval."""

    def __init__(self, workspace_root: Path, store: RepositoryGraphStore) -> None:
        self.workspace_root = workspace_root.resolve()
        self.store = store

    def retrieve(
        self,
        parsed_task: ParsedTask,
        strategy: str = "structural_graph",
        token_budget: int = 3500,
    ) -> RetrievalResult:
        """Retrieve relevant context according to the selected strategy within token_budget."""
        t0 = time.perf_counter()
        dispatch = {
            "sequential": self._retrieve_sequential,
            "keyword": self._retrieve_keyword,
            "structural_graph": self._retrieve_structural_graph,
        }
        fn = dispatch.get(strategy)
        if fn is None:
            raise ValueError(f"Unknown retrieval strategy: {strategy!r}")

        slices, inspected, depth = fn(parsed_task, token_budget)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        total_tokens = sum(s.tokens for s in slices)
        return RetrievalResult(
            strategy=strategy,
            slices=slices,
            total_tokens=total_tokens,
            files_inspected=inspected,
            elapsed_ms=elapsed_ms,
            dependency_depth=depth,
        )

    def _read_lines(self, rel_path: str) -> list[str]:
        fpath = self.workspace_root / rel_path
        try:
            return fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []

    def _pack_full_files(
        self,
        ordered_paths: list[tuple[str, float, str]],
        token_budget: int,
    ) -> list[RetrievedSlice]:
        slices: list[RetrievedSlice] = []
        used = 0
        for rel_path, score, reason in ordered_paths:
            lines = self._read_lines(rel_path)
            if not lines:
                continue
            text = "\n".join(lines)
            toks = estimate_tokens(text)
            if used + toks > token_budget:
                remaining = token_budget - used
                if remaining < 80:
                    break
                # Truncate to fit budget
                max_chars = remaining * 4
                truncated_lines = []
                chars = 0
                for ln in lines:
                    if chars + len(ln) + 1 > max_chars:
                        break
                    truncated_lines.append(ln)
                    chars += len(ln) + 1
                if not truncated_lines:
                    break
                text = "\n".join(truncated_lines)
                toks = estimate_tokens(text)
                end_line = len(truncated_lines)
            else:
                end_line = len(lines)
            slices.append(
                RetrievedSlice(
                    path=rel_path,
                    content=text,
                    start_line=1,
                    end_line=end_line,
                    relevance=round(score, 3),
                    reason=reason,
                    tokens=toks,
                )
            )
            used += toks
        return slices

    def _retrieve_sequential(
        self, parsed_task: ParsedTask, token_budget: int
    ) -> tuple[list[RetrievedSlice], int, int]:
        """Approach A: sequentially read project files in sorted order."""
        all_files = self.store.list_files()
        ordered = [(str(f["path"]), 1.0, "sequential_scan") for f in all_files]
        slices = self._pack_full_files(ordered, token_budget)
        return slices, len(all_files), 0

    def _retrieve_keyword(
        self, parsed_task: ParsedTask, token_budget: int
    ) -> tuple[list[RetrievedSlice], int, int]:
        """Approach B: SQLite FTS5 keyword retrieval without dependency graph propagation."""
        hints_and_kw = list(dict.fromkeys(parsed_task.symbol_hints + parsed_task.keywords))
        hits = self.store.search_fts(hints_and_kw, limit=16)
        ordered: list[tuple[str, float, str]] = []
        seen: set[str] = set()
        for tf in parsed_task.spec.target_files:
            if tf not in seen:
                seen.add(tf)
                ordered.append((tf, 1.0, "explicit_target"))
        for hit in hits:
            path = str(hit["path"])
            if path not in seen:
                seen.add(path)
                # bm25 returns more negative values for stronger matches
                score = max(0.1, min(0.99, 1.0 / (1.0 + abs(float(hit["rank"])))))
                ordered.append((path, score, "fts5_keyword"))
        slices = self._pack_full_files(ordered, token_budget)
        return slices, len(slices), 0

    def _retrieve_structural_graph(
        self, parsed_task: ParsedTask, token_budget: int
    ) -> tuple[list[RetrievedSlice], int, int]:
        """Approach C: persistent AST symbol + dependency graph + targeted symbol slicing."""
        file_scores: dict[str, float] = {}
        reasons: dict[str, str] = {}
        seed_files: list[str] = []

        def boost(path: str, amount: float, reason: str) -> None:
            file_scores[path] = file_scores.get(path, 0.0) + amount
            reasons.setdefault(path, reason)

        for tf in parsed_task.spec.target_files:
            boost(tf, 5.0, "explicit_target")
            seed_files.append(tf)

        matched_syms = self.store.find_symbols(parsed_task.symbol_hints + parsed_task.keywords)
        matched_sym_by_file: dict[str, list[dict[str, object]]] = {}
        for sym in matched_syms:
            fp = str(sym["file_path"])
            matched_sym_by_file.setdefault(fp, []).append(sym)
            boost(fp, 3.0 if sym["name"] in parsed_task.symbol_hints else 1.5, f"symbol:{sym['qualname']}")
            if fp not in seed_files:
                seed_files.append(fp)

        for hit in self.store.search_fts(parsed_task.keywords, limit=8):
            fp = str(hit["path"])
            boost(fp, 1.2, "fts_seed")
            if fp not in seed_files:
                seed_files.append(fp)

        # Graph propagation (2-hop dependency + test neighborhood expansion)
        max_depth = 0
        edges_traversed = 0
        queue: deque[tuple[str, int, float]] = deque((s, 0, file_scores.get(s, 1.0)) for s in seed_files[:6])
        visited_hops: dict[str, int] = {s: 0 for s in seed_files[:6]}

        while queue:
            cur_file, depth, cur_score = queue.popleft()
            max_depth = max(max_depth, depth)
            if depth >= 2:
                continue
            for edge in self.store.get_neighbors(cur_file):
                edges_traversed += 1
                neighbor = str(edge["dst_file"]) if edge["src_file"] == cur_file else str(edge["src_file"])
                if neighbor in visited_hops:
                    continue
                etype = str(edge["edge_type"])
                decay = 0.65 if etype == "calls" else (0.55 if etype == "imports" else 0.40)
                boost(neighbor, cur_score * decay * 0.5, f"graph_{etype}_hop{depth + 1}")
                visited_hops[neighbor] = depth + 1
                queue.append((neighbor, depth + 1, cur_score * decay))

        if max_depth == 0 and edges_traversed > 0:
            max_depth = 1

        ranked = sorted(file_scores.items(), key=lambda item: (-item[1], item[0]))
        slices: list[RetrievedSlice] = []
        used = 0
        inspected_files: set[str] = set()
        top_score = ranked[0][1] if ranked else 0.0
        min_relevance = max(0.35, top_score * 0.12)

        for fp, score in ranked:
            if used >= token_budget:
                break
            if slices and score < min_relevance:
                break
            lines = self._read_lines(fp)
            if not lines:
                continue
            inspected_files.add(fp)
            is_primary = fp in parsed_task.spec.target_files or fp in matched_sym_by_file

            remaining = token_budget - used
            # Full file only when primary and compact (<=120 lines); otherwise targeted symbol/signature slices!
            if is_primary and len(lines) <= 120:
                snippet = "\n".join(lines)
                s_line, e_line = 1, len(lines)
                reason = reasons.get(fp, "primary_file")
            else:
                snippet, s_line, e_line = self._extract_targeted_slice(
                    fp, lines, matched_sym_by_file.get(fp, []), max_tokens=remaining
                )
                reason = reasons.get(fp, "graph_slice")

            toks = estimate_tokens(snippet)
            if used + toks > token_budget:
                if used == 0 or (is_primary and remaining >= 160):
                    # Trim leading lines of the snippet to fit inside remaining budget
                    snip_lines = snippet.splitlines()
                    lo, hi = 1, len(snip_lines)
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if estimate_tokens("\n".join(snip_lines[:mid])) <= remaining:
                            lo = mid
                        else:
                            hi = mid - 1
                    snippet = "\n".join(snip_lines[: max(1, lo)])
                    e_line = min(e_line, s_line + max(1, lo) - 1)
                    toks = estimate_tokens(snippet)
                    if used + toks > token_budget:
                        continue
                else:
                    continue

            slices.append(
                RetrievedSlice(
                    path=fp,
                    content=snippet,
                    start_line=s_line,
                    end_line=e_line,
                    relevance=round(score, 3),
                    reason=reason,
                    tokens=toks,
                )
            )
            used += toks

        return slices, len(inspected_files), max_depth

    def _extract_targeted_slice(
        self,
        rel_path: str,
        lines: list[str],
        matched_syms: list[dict[str, object]],
        max_tokens: int | None = None,
    ) -> tuple[str, int, int]:
        """Return import header + matched symbol bodies or structural outline to save context tokens."""
        header_end = min(len(lines), 15)
        import_lines = [
            f"{i}: {ln}"
            for i, ln in enumerate(lines[:header_end], start=1)
            if ln.startswith(("import ", "from "))
        ]
        if matched_syms:
            raw_spans = [
                (max(1, int(s["start_line"])), min(len(lines), int(s["end_line"])))
                for s in matched_syms[:6]
            ]
            # Collapse huge enclosing spans (>120 lines) only when multiple inner symbols matched
            spans: list[tuple[int, int]] = []
            for idx, (sl, el) in enumerate(raw_spans):
                inner_count = sum(
                    1
                    for j, (osl, oel) in enumerate(raw_spans)
                    if j != idx and sl <= osl and oel <= el and (oel - osl) < (el - sl)
                )
                if inner_count >= 2 and (el - sl + 1) > 120:
                    spans.append((sl, min(el, sl + 4)))
                else:
                    spans.append((sl, el))

            merged: list[tuple[int, int]] = []
            for sl, el in sorted(spans):
                if merged and sl <= merged[-1][1] + 1:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], el))
                else:
                    merged.append((sl, el))

            chunks: list[str] = ["\n".join(import_lines)] if import_lines else []
            min_line, max_line = merged[0]
            for sl, el in merged[:5]:
                body = "\n".join(lines[sl - 1 : el])
                candidate = "\n...\n".join([*chunks, body])
                if max_tokens and len(chunks) > (1 if import_lines else 0) and estimate_tokens(candidate) > max_tokens:
                    break
                chunks.append(body)
                min_line = min(min_line, sl)
                max_line = max(max_line, el)
            return "\n...\n".join(chunks), min_line, max_line

        # Neighbor dependency file: provide compact structural outline (signatures + docstrings)
        all_syms = self.store.get_file_symbols(rel_path)
        if all_syms:
            outline = list(import_lines)
            for sym in all_syms[:20]:
                doc = f"  # {sym['docstring']}" if sym["docstring"] else ""
                outline.append(f"# L{sym['start_line']}-{sym['end_line']}: {sym['signature']}{doc}")
            return "\n".join(outline), 1, len(lines)

        head = "\n".join(lines[: min(40, len(lines))])
        return head, 1, min(40, len(lines))

    def build_solution_plan(
        self,
        parsed_task: ParsedTask,
        retrieval: RetrievalResult,
        strategy: EditStrategy,
    ) -> str:
        """Build a deterministic AST-grounded problem-solving plan before code generation."""
        slice_paths = [sl.path for sl in retrieval.slices]
        targets = parsed_task.spec.target_files or slice_paths[:2]
        neighbor_paths: list[str] = []
        for fp in targets[:3]:
            for edge in self.store.get_neighbors(fp):
                nb = str(edge["dst_file"]) if edge["src_file"] == fp else str(edge["src_file"])
                if nb not in targets and nb not in neighbor_paths:
                    neighbor_paths.append(nb)

        matched_syms = [
            str(sym["name"])
            for sym in self.store.find_symbols(parsed_task.symbol_hints + parsed_task.keywords)[:3]
        ]
        return (
            f"SOLUTION PLAN ({strategy.value}): targets={targets or ['infer']}; "
            f"symbols={matched_syms or ['module']}; deps={neighbor_paths[:3] or ['none']} -> gate+tests."
        )

    def expand_retrieval(
        self,
        current: RetrievalResult,
        extra_paths: list[str] | None = None,
        extra_keywords: list[str] | None = None,
        additional_budget: int = 800,
    ) -> RetrievalResult:
        """Expand an existing RetrievalResult with missing files, graph neighbors, or symbol hits."""
        existing_by_path = {sl.path: idx for idx, sl in enumerate(current.slices)}
        candidates: list[tuple[str, float, str]] = []
        seen_cand: set[str] = set()
        explicit_set = {p.strip().replace("\\", "/") for p in (extra_paths or []) if p.strip()}

        def _queue(fp: str, score: float, reason: str, allow_upgrade: bool = False) -> None:
            norm = fp.strip().replace("\\", "/")
            if not norm or norm in seen_cand:
                return
            if norm in existing_by_path and not allow_upgrade:
                return
            seen_cand.add(norm)
            candidates.append((norm, score, reason))

        for fp in extra_paths or []:
            _queue(fp, 5.0, "requested_or_traceback", allow_upgrade=True)
        if extra_keywords:
            for sym in self.store.find_symbols(extra_keywords):
                _queue(str(sym["file_path"]), 3.0, f"expanded_sym:{sym['qualname']}")
            for hit in self.store.search_fts(extra_keywords, limit=6):
                _queue(str(hit["path"]), 1.8, "expanded_fts")
        for sl in current.slices[:4]:
            for edge in self.store.get_neighbors(sl.path):
                nb = str(edge["dst_file"]) if edge["src_file"] == sl.path else str(edge["src_file"])
                _queue(nb, 1.5, f"expanded_{edge['edge_type']}")

        if not candidates or additional_budget <= 0:
            return current

        new_slices = list(current.slices)
        used = 0
        added_files = 0
        for fp, score, reason in sorted(candidates, key=lambda it: (-it[1], it[0])):
            if used >= additional_budget:
                break
            lines = self._read_lines(fp)
            if not lines:
                continue
            if fp in explicit_set and fp in existing_by_path:
                # Upgrade partial slice to full file (or expanded window) on explicit request
                max_lines = min(len(lines), 1000)
                snippet, s_line, e_line = "\n".join(lines[:max_lines]), 1, max_lines
                toks = estimate_tokens(snippet)
                new_slices[existing_by_path[fp]] = RetrievedSlice(
                    path=fp,
                    content=snippet,
                    start_line=s_line,
                    end_line=e_line,
                    relevance=round(score, 3),
                    reason=reason,
                    tokens=toks,
                )
                used += toks
                continue
            added_files += 1
            if len(lines) <= 100:
                snippet, s_line, e_line = "\n".join(lines), 1, len(lines)
            else:
                snippet, s_line, e_line = self._extract_targeted_slice(fp, lines, [])
            toks = estimate_tokens(snippet)
            if used + toks > additional_budget and used > 0:
                continue
            new_slices.append(
                RetrievedSlice(
                    path=fp,
                    content=snippet,
                    start_line=s_line,
                    end_line=e_line,
                    relevance=round(score, 3),
                    reason=reason,
                    tokens=toks,
                )
            )
            used += toks

        if added_files == 0:
            return current

        return RetrievalResult(
            strategy=f"{current.strategy}+expanded",
            slices=new_slices,
            total_tokens=sum(s.tokens for s in new_slices),
            files_inspected=current.files_inspected + added_files,
            elapsed_ms=current.elapsed_ms,
            dependency_depth=max(current.dependency_depth, 2),
        )
