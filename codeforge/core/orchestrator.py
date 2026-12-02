"""Bounded-rational Active Inference orchestrator coordinating all CODEFORGE layers."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

from codeforge.config import CodeforgeConfig
from codeforge.core.state import (
    EditStrategy,
    ExecutionOutcome,
    FailureCategory,
    FileEdit,
    ParsedTask,
    PatchCandidate,
    StrategyTier,
    TaskResult,
    TaskSpec,
)
from codeforge.core.task_parser import TaskParser
from codeforge.execution.patcher import apply_edits_to_dir, parse_context_requests, parse_model_edits
from codeforge.execution.static_gate import StaticPruningGate
from codeforge.execution.test_runner import TestRunner
from codeforge.intelligence.ast_tools import DeterministicToolbox
from codeforge.intelligence.features import TaskFeatureExtractor, TaskFeatureVector
from codeforge.intelligence.memory import ExperienceMemory, ProceduralStrategy
from codeforge.intelligence.router import AdaptiveRouter
from codeforge.learning.trajectory_logger import TrajectoryLogger
from codeforge.models.adapters import TieredModelRegistry
from codeforge.models.base import ModelRequest
from codeforge.models.prompts import SYSTEM_PROMPT, build_initial_prompt, build_repair_prompt
from codeforge.repository.repo_map import RepoMapBuilder
from codeforge.repository.retriever import RetrievalResult, RepositoryRetriever
from codeforge.repository.store import RepositoryGraphStore
from codeforge.verification.adversarial import AdversarialProbeGenerator


class Orchestrator:
    """Runs repository retrieval, adaptive routing, static pruning, sandboxed search, and learning."""

    def __init__(
        self,
        config: CodeforgeConfig,
        registry: TieredModelRegistry | None = None,
        router: AdaptiveRouter | None = None,
        memory: ExperienceMemory | None = None,
    ) -> None:
        self.config = config
        self.workspace_root = config.workspace_root.resolve()
        state_dir = config.resolved_state_dir()

        self.store = RepositoryGraphStore(state_dir / "repo_graph.db")
        self.repo_map_builder = RepoMapBuilder(self.store)
        self.retriever = RepositoryRetriever(self.workspace_root, self.store)
        self.task_parser = TaskParser()
        self.feature_extractor = TaskFeatureExtractor()
        self.toolbox = DeterministicToolbox()
        self.static_gate = StaticPruningGate(use_ruff_if_available=False)
        self.test_runner = TestRunner(
            timeout_seconds=config.sandbox_timeout_seconds,
            prefer_docker=config.prefer_docker_sandbox,
        )
        self.adversarial = AdversarialProbeGenerator(timeout_seconds=min(8.0, config.sandbox_timeout_seconds))
        self.registry = registry or TieredModelRegistry({})
        self.router = router or AdaptiveRouter(
            policy=config.routing_policy,
            weights_path=state_dir / "router_weights.json",
        )
        self.memory = memory or ExperienceMemory(state_dir / "experience_memory.db")
        self.trajectory_logger = TrajectoryLogger(state_dir / "trajectories.jsonl")

    def close(self) -> None:
        """Release persistent SQLite handles."""
        self.store.close()
        self.memory.close()

    def __enter__(self) -> Orchestrator:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def solve(self, spec: TaskSpec, apply_to_workspace: bool = False) -> TaskResult:
        """Execute the end-to-end CODEFORGE loop for a single TaskSpec."""
        t0 = time.perf_counter()
        self.store.index_workspace(self.workspace_root)
        parsed = self.task_parser.parse(spec)
        retrieval = self.retriever.retrieve(
            parsed,
            strategy=self.config.context_strategy,
            token_budget=self.config.max_context_tokens,
        )
        features = self.feature_extractor.extract(parsed, self.store, retrieval)
        test_cmd = spec.test_command or self.test_runner.default_test_command(self.workspace_root)
        verification_files = (
            spec.metadata.get("verification_files") if isinstance(spec.metadata, dict) else None
        )
        baseline_failures = self.test_runner.capture_baseline_failures(self.workspace_root, test_cmd)

        routing = self.router.route(features, allow_escalation=self.config.allow_escalation)
        candidates: list[PatchCandidate] = []
        prior_failures_seen: list[FailureCategory] = []

        total_model_calls = 0
        total_in_tokens = 0
        total_out_tokens = 0
        total_model_cost = 0.0
        total_cpu_sec = 0.0
        peak_rss_mb = 0.0
        escalations = 0
        winning_candidate: PatchCandidate | None = None
        last_prompt = ""
        last_plan = ""
        final_inspected_files = retrieval.files_inspected

        attempted_tiers = 0
        tried_adapters: list[object] = []
        for idx, tier in enumerate(routing.escalation_ladder):
            if tier == StrategyTier.DETERMINISTIC_TOOL:
                if not parsed.is_deterministic_eligible or not parsed.deterministic_action:
                    continue
                if attempted_tiers > 0:
                    escalations += 1
                attempted_tiers += 1
                cand = self._run_deterministic_tier(
                    parsed, test_cmd, baseline_failures, extra_files=verification_files
                )
                candidates.append(cand)
                if cand.execution:
                    total_cpu_sec += cand.execution.cpu_time_sec
                    peak_rss_mb = max(peak_rss_mb, cand.execution.peak_rss_mb)
                    if cand.execution.passed:
                        winning_candidate = cand
                        break
                    prior_failures_seen.append(cand.execution.failure_category)
                continue

            if not self.registry.has(tier):
                continue
            adapter_obj = self.registry.get(tier)
            if any(adapter_obj is prev for prev in tried_adapters):
                continue
            tried_adapters.append(adapter_obj)
            has_escalation_fallback = any(
                next_t != StrategyTier.DETERMINISTIC_TOOL
                and self.registry.has(next_t)
                and self.registry.get(next_t) is not adapter_obj
                and all(self.registry.get(next_t) is not prev for prev in tried_adapters)
                for next_t in routing.escalation_ladder[idx + 1 :]
            )

            if attempted_tiers > 0:
                escalations += 1
            attempted_tiers += 1

            tier_winner, tier_cands, stats = self._run_model_tier(
                parsed=parsed,
                retrieval=retrieval,
                features=features,
                tier=tier,
                strategy_order=routing.recommended_strategies,
                test_cmd=test_cmd,
                baseline_failures=baseline_failures,
                prior_failures=prior_failures_seen,
                fast_probe=bool(has_escalation_fallback and tier == StrategyTier.SMALL_MODEL),
                extra_files=verification_files,
            )
            candidates.extend(tier_cands)
            total_model_calls += stats["calls"]
            total_in_tokens += stats["in_tokens"]
            total_out_tokens += stats["out_tokens"]
            total_model_cost += stats["cost_usd"]
            total_cpu_sec += stats["cpu_sec"]
            peak_rss_mb = max(peak_rss_mb, stats["peak_rss_mb"])
            last_prompt = stats["last_prompt"] or last_prompt
            last_plan = stats["last_plan"] or last_plan
            final_inspected_files = max(final_inspected_files, int(stats["files_inspected"]))

            if tier_winner is not None:
                winning_candidate = tier_winner
                break

        best_candidate = winning_candidate or (max(candidates, key=lambda c: c.score) if candidates else None)
        success = winning_candidate is not None

        adv_passed, adv_total = 0, 0
        if success and self.config.enable_adversarial_tests and winning_candidate is not None:
            adv = self.adversarial.probe(self.workspace_root, winning_candidate.edits)
            adv_passed, adv_total = adv.probes_passed, adv.probes_generated

        if success and apply_to_workspace and winning_candidate is not None:
            apply_edits_to_dir(self.workspace_root, winning_candidate.edits)

        wall_time = round(time.perf_counter() - t0, 4)
        exec_cost = total_cpu_sec * self.config.execution_cost_per_cpu_sec
        total_cost = round(total_model_cost + exec_cost, 8)

        strategy_used = best_candidate.tier if best_candidate else routing.initial_tier
        is_model_call_err = bool(
            best_candidate
            and best_candidate.execution is None
            and best_candidate.static_gate is None
            and best_candidate.reasoning_trace.startswith("Model call error:")
        )
        fail_cat = (
            FailureCategory.NONE
            if success
            else (
                best_candidate.execution.failure_category
                if best_candidate and best_candidate.execution
                else (FailureCategory.INTEGRATION if is_model_call_err else FailureCategory.SYNTAX)
            )
        )
        err_sum = (
            ""
            if success
            else (
                best_candidate.execution.localized_error
                if best_candidate and best_candidate.execution
                else (
                    "; ".join(best_candidate.static_gate.errors)
                    if best_candidate and best_candidate.static_gate
                    else (
                        best_candidate.reasoning_trace
                        if is_model_call_err
                        else "No executable candidate produced."
                    )
                )
            )
        )

        # Online learning updates (bandit + verified memory + trajectory dataset)
        self.router.update(features, strategy_used, success=success, cost_usd=total_cost)
        if self.config.enable_memory:
            self.memory.record_episode(
                task_id=spec.task_id,
                intent=parsed.intent,
                strategy_used=strategy_used.value,
                failure_category=fail_cat,
                success=success,
                cost_usd=total_cost,
                wall_time_sec=wall_time,
                summary=err_sum or f"Verified in {len(candidates)} candidate(s)",
            )
            if success and prior_failures_seen and winning_candidate is not None:
                self.memory.promote_verified_strategy(
                    intent=parsed.intent,
                    prior_failure=prior_failures_seen[-1],
                    keywords=parsed.keywords,
                    guidance=winning_candidate.reasoning_trace or f"Resolved after {prior_failures_seen[-1].value}",
                )

        result = TaskResult(
            task_id=spec.task_id,
            success=success,
            strategy_used=strategy_used,
            escalations=escalations,
            iterations=len(candidates),
            model_calls=total_model_calls,
            input_tokens=total_in_tokens,
            output_tokens=total_out_tokens,
            context_files_inspected=final_inspected_files,
            wall_time_sec=wall_time,
            cpu_time_sec=round(total_cpu_sec, 4),
            peak_rss_mb=round(peak_rss_mb, 2),
            total_cost_usd=total_cost,
            applied_edits=winning_candidate.edits if winning_candidate else [],
            best_candidate=best_candidate,
            failure_category=fail_cat,
            error_summary=err_sum,
            adversarial_probes_passed=adv_passed,
            adversarial_probes_total=adv_total,
            solution_strategy=(
                best_candidate.solution_strategy
                if best_candidate
                else routing.recommended_strategies[0].value
            ),
            plan_summary=last_plan,
        )

        if self.config.log_trajectories:
            self.trajectory_logger.log(
                spec=spec,
                context_strategy=self.config.context_strategy,
                prompt=last_prompt or parsed.spec.description,
                candidates=candidates,
                result=result,
                test_command=test_cmd,
            )

        return result

    def _run_deterministic_tier(
        self,
        parsed: ParsedTask,
        test_cmd: list[str],
        baseline_failures: set[str],
        extra_files: dict[str, str] | None = None,
    ) -> PatchCandidate:
        assert parsed.deterministic_action is not None
        try:
            edits = self.toolbox.execute(self.workspace_root, parsed.deterministic_action)
        except Exception as exc:
            return PatchCandidate(
                candidate_id="det-0",
                tier=StrategyTier.DETERMINISTIC_TOOL,
                edits=[],
                reasoning_trace=f"Deterministic error: {exc}",
            )

        gate = self.static_gate.check(self.workspace_root, edits)
        outcome: ExecutionOutcome | None = None
        if gate.passed:
            outcome = self.test_runner.verify(
                self.workspace_root,
                edits,
                command=test_cmd,
                baseline_failures=baseline_failures,
                extra_files=extra_files,
            )
        return PatchCandidate(
            candidate_id="det-0",
            tier=StrategyTier.DETERMINISTIC_TOOL,
            edits=edits,
            reasoning_trace="Zero-token AST deterministic execution",
            static_gate=gate,
            execution=outcome,
        )

    def _choose_branch_strategy(
        self,
        strategy_order: list[EditStrategy],
        sample_idx: int,
        parent_branch: PatchCandidate | None,
    ) -> EditStrategy:
        """Select a branch strategy: diverse on initial beam, adaptive pivot after regression."""
        order = strategy_order or [EditStrategy.SURGICAL_SINGLE_FN]
        if parent_branch is None:
            return order[sample_idx % len(order)]
        prior_strat = parent_branch.solution_strategy
        regressed = bool(parent_branch.execution and parent_branch.execution.regression_count > 0)
        if regressed or (parent_branch.iteration >= 1):
            for st in order:
                if st.value != prior_strat:
                    return st
        try:
            return EditStrategy(prior_strat)
        except ValueError:
            return order[0]

    def _maybe_expand_context(
        self,
        active_retrieval: RetrievalResult,
        requested_paths: list[str],
        text_signal: str,
        regressed: bool = False,
    ) -> RetrievalResult:
        """Expand retrieval when model asks for files or failure indicates missing cross-module context."""
        if not self.config.enable_dynamic_context_expansion:
            return active_retrieval
        cross_module_cues = (
            "ImportError",
            "ModuleNotFoundError",
            "NameError",
            "AttributeError",
            "Undefined name",
        )
        has_missing_dep = bool(requested_paths) or regressed or any(cue in text_signal for cue in cross_module_cues)
        if not has_missing_dep:
            return active_retrieval
        stop_words = {"self", "None", "True", "False", "line", "file", "test", "tests", "error", "assert", "return"}
        path_hits = [p for p in re.findall(r"([\w./\\-]+\.py)", text_signal) if not p.endswith("syntax.py")]
        ident_hits = [
            w for w in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", text_signal)
            if len(w) >= 4 and w not in stop_words
        ][:8]
        extra_paths = list(dict.fromkeys([*requested_paths, *path_hits]))
        if not extra_paths and not ident_hits:
            return active_retrieval
        return self.retriever.expand_retrieval(
            active_retrieval,
            extra_paths=extra_paths,
            extra_keywords=ident_hits,
            additional_budget=600,
        )

    def _run_model_tier(
        self,
        parsed: ParsedTask,
        retrieval: RetrievalResult,
        features: TaskFeatureVector,
        tier: StrategyTier,
        strategy_order: list[EditStrategy],
        test_cmd: list[str],
        baseline_failures: set[str],
        prior_failures: list[FailureCategory],
        fast_probe: bool = False,
        extra_files: dict[str, str] | None = None,
    ) -> tuple[PatchCandidate | None, list[PatchCandidate], dict]:
        adapter = self.registry.get(tier)
        tier_cands: list[PatchCandidate] = []
        calls = 0
        in_tok = 0
        out_tok = 0
        cost = 0.0
        cpu_sec = 0.0
        peak_rss = 0.0
        last_prompt = ""
        last_plan = ""
        active_retrieval = retrieval

        # Active-inference frontier tree search: diverse EditStrategies at root, then adaptive repair
        frontier: list[PatchCandidate] = []
        expanded_ids: set[str] = set()
        seen_edit_hashes: set[str] = set()
        repo_map = (
            self.repo_map_builder.build(max_tokens=320)
            if (self.config.include_repo_map and self.config.context_strategy == "structural_graph")
            else ""
        )

        def _pack_stats() -> dict:
            return {
                "calls": calls,
                "in_tokens": in_tok,
                "out_tokens": out_tok,
                "cost_usd": cost,
                "cpu_sec": cpu_sec,
                "peak_rss_mb": peak_rss,
                "last_prompt": last_prompt,
                "last_plan": last_plan,
                "files_inspected": active_retrieval.files_inspected,
            }

        tier_max_iters = min(self.config.max_repair_iterations, 2) if fast_probe else self.config.max_repair_iterations
        tier_beam = 1 if fast_probe else self.config.beam_width
        for iteration in range(tier_max_iters):
            mem_hints: list[ProceduralStrategy] = []
            if self.config.enable_memory:
                last_fail = prior_failures[-1] if prior_failures else None
                mem_hints = self.memory.retrieve_strategies(parsed.intent, last_fail, limit=3)

            parent_branch: PatchCandidate | None = None
            if iteration > 0 and frontier:
                unexpanded = [c for c in sorted(frontier, key=lambda c: c.score, reverse=True) if c.candidate_id not in expanded_ids]
                parent_branch = unexpanded[0] if unexpanded else max(frontier, key=lambda c: c.score)
                expanded_ids.add(parent_branch.candidate_id)

            n_samples = tier_beam if (iteration == 0 and parent_branch is None) else 1
            for sample_idx in range(n_samples):
                branch_strategy = self._choose_branch_strategy(strategy_order, sample_idx, parent_branch)
                if (
                    branch_strategy == EditStrategy.EXPAND_CONTEXT_FIRST
                    and self.config.enable_dynamic_context_expansion
                    and "+expanded" not in active_retrieval.strategy
                    and self.config.context_strategy == "structural_graph"
                ):
                    active_retrieval = self.retriever.expand_retrieval(
                        active_retrieval,
                        extra_keywords=parsed.symbol_hints + parsed.keywords,
                        additional_budget=600,
                    )

                if parent_branch is None:
                    plan_text = self.retriever.build_solution_plan(parsed, active_retrieval, branch_strategy)
                    last_plan = plan_text
                    prompt = build_initial_prompt(
                        parsed,
                        active_retrieval,
                        procedural_hints=mem_hints,
                        repo_map=repo_map,
                        solution_strategy=branch_strategy.value,
                        solution_plan=plan_text,
                    )
                    feedback_str = ""
                    temp = 0.1 if sample_idx == 0 else min(0.6, 0.2 + 0.15 * sample_idx)
                else:
                    fail_cat = (
                        parent_branch.execution.failure_category.value
                        if parent_branch.execution
                        else FailureCategory.SYNTAX.value
                    )
                    feedback_str = (
                        parent_branch.execution.localized_error
                        if parent_branch.execution and parent_branch.execution.localized_error
                        else "; ".join(parent_branch.static_gate.errors if parent_branch.static_gate else [])
                    )
                    regressed = bool(parent_branch.execution and parent_branch.execution.regression_count > 0)
                    active_retrieval = self._maybe_expand_context(
                        active_retrieval, [], feedback_str, regressed=regressed
                    )
                    prompt = build_repair_prompt(
                        parsed,
                        parent_branch,
                        failure_category=fail_cat,
                        localized_error=feedback_str,
                        retrieval=active_retrieval,
                        procedural_hints=mem_hints,
                        solution_strategy=branch_strategy.value,
                    )
                    temp = 0.2

                last_prompt = prompt
                try:
                    resp = adapter.generate(
                        ModelRequest(
                            task_id=parsed.spec.task_id,
                            tier=tier,
                            system_prompt=SYSTEM_PROMPT,
                            user_prompt=prompt,
                            temperature=temp,
                            attempt=iteration,
                            feedback=feedback_str,
                            metadata={"sample_idx": sample_idx, "solution_strategy": branch_strategy.value},
                        )
                    )
                except Exception as exc:
                    cand = PatchCandidate(
                        candidate_id=f"{tier.value}-it{iteration}-s{sample_idx}",
                        tier=tier,
                        edits=[],
                        reasoning_trace=f"Model call error: {exc}",
                        parent_id=parent_branch.candidate_id if parent_branch else None,
                        iteration=iteration,
                        solution_strategy=branch_strategy.value,
                    )
                    tier_cands.append(cand)
                    prior_failures.append(FailureCategory.INTEGRATION)
                    continue
                calls += 1
                in_tok += resp.input_tokens
                out_tok += resp.output_tokens
                cost += resp.cost_usd

                req_paths = parse_context_requests(resp.raw_text, self.workspace_root)
                try:
                    edits = parse_model_edits(
                        resp.raw_text,
                        self.workspace_root,
                        default_targets=parsed.spec.target_files,
                    )
                except Exception as exc:
                    edits = []
                    resp_trace = f"{resp.reasoning_trace} [parse error: {exc}]".strip()
                else:
                    resp_trace = resp.reasoning_trace

                if req_paths and not edits:
                    active_retrieval = self._maybe_expand_context(active_retrieval, req_paths, resp.raw_text)
                    resp_trace = f"{resp_trace} [expanded context: {', '.join(req_paths)}]".strip()
                elif not edits and "[parse error:" not in resp_trace:
                    preview = resp.raw_text.replace("\n", "\\n")[:220]
                    resp_trace = f"{resp_trace} [unparsed {len(resp.raw_text)}c: {preview}]".strip()

                cand = PatchCandidate(
                    candidate_id=f"{tier.value}-it{iteration}-s{sample_idx}",
                    tier=tier,
                    edits=edits,
                    reasoning_trace=resp_trace,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    model_cost_usd=resp.cost_usd,
                    parent_id=parent_branch.candidate_id if parent_branch else None,
                    iteration=iteration,
                    solution_strategy=branch_strategy.value,
                )
                edit_sig = hashlib.sha256(
                    "\0".join(f"{e.path}\0{e.new_content}" for e in edits).encode("utf-8")
                ).hexdigest()
                if edits and edit_sig in seen_edit_hashes:
                    continue
                seen_edit_hashes.add(edit_sig)

                if self.config.enable_static_gate:
                    cand.static_gate = self.static_gate.check(self.workspace_root, edits)
                else:
                    from codeforge.core.state import StaticGateResult

                    cand.static_gate = StaticGateResult(passed=bool(edits), elapsed_ms=0.0)

                if cand.static_gate.passed:
                    cand.execution = self.test_runner.verify(
                        self.workspace_root,
                        edits,
                        command=test_cmd,
                        baseline_failures=baseline_failures,
                        extra_files=extra_files,
                    )
                    cpu_sec += cand.execution.cpu_time_sec
                    peak_rss = max(peak_rss, cand.execution.peak_rss_mb)
                    if not cand.execution.passed:
                        prior_failures.append(cand.execution.failure_category)
                    if self.config.enable_strategy_bandit:
                        self.router.update_strategy(
                            features,
                            branch_strategy,
                            passed=cand.execution.passed,
                            pass_ratio=cand.execution.pass_ratio,
                            regression_count=cand.execution.regression_count,
                        )
                else:
                    prior_failures.append(FailureCategory.SYNTAX)
                    if self.config.enable_strategy_bandit:
                        self.router.update_strategy(
                            features,
                            branch_strategy,
                            passed=False,
                            pass_ratio=0.0,
                            regression_count=0,
                        )

                tier_cands.append(cand)
                frontier.append(cand)
                if cand.execution and cand.execution.passed:
                    return cand, tier_cands, _pack_stats()

        return None, tier_cands, _pack_stats()
