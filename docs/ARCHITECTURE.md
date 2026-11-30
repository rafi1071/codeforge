# CODEFORGE Architecture & Design Principles

## Core Thesis
Standard LLMs treat code generation as single-pass token prediction ("System 1"), wasting compute by sending every task to the largest model and re-reading raw repository files repeatedly. CODEFORGE approaches coding as **bounded-rational search over verified program states**:

1. **World Model (`codeforge/repository/`)**:
   - Incremental SHA-256 scanner + Python `ast` symbol/call/import extractor with regex fallback for syntactically broken files.
   - Persistent SQLite + FTS5 graph store (`repo_graph.db`) tracking files, AST symbols, signatures, cyclomatic complexity, and `imports`/`calls`/`tests` edges.
   - Three comparable retrieval engines (`sequential`, `keyword`, `structural_graph`) enabling controlled measurement of context token reduction and target-file recall.

2. **Zero-Token Tier & `<10ms` Static Pruning Gate (`codeforge/intelligence/ast_tools.py`, `codeforge/execution/static_gate.py`)**:
   - Mechanical edits (identifier renames, unused import pruning) run via deterministic Python `tokenize`/`ast` tools with `$0.00` inference cost.
   - Every candidate patch is checked with `ast.parse`, `compile()`, scope undefined-name analysis, and path-traversal validation *before* spawning an execution sandbox.

3. **Execution Feedback as Surprise Signal (`codeforge/execution/`)**:
   - Isolated ephemeral subprocess sandbox with stripped environment variables (no leaked host credentials), wall-clock timeouts, and CPU/RSS telemetry.
   - Automated `unittest`/`pytest` verification scoring pass ratio, regression delta against baseline failures, and 8-category failure classification (`syntax`, `type`, `logic`, `integration`, `dependency`, `regression`, `security`, `test_quality`).
   - Typed boundary probing via `AdversarialProbeGenerator`.

4. **Adaptive Reasoning Router & Verified Memory (`codeforge/intelligence/`)**:
   - Extracts measurable features (`TaskFeatureExtractor`) and chooses along the compute ladder (`deterministic_tool -> small_model -> medium_model -> strong_model`).
   - Supports fixed baselines (`always_strong`, `always_small`), threshold `rule`, and an online contextual UCB bandit (`adaptive_bandit`) optimizing verified success penalized by cost.
   - Three SQLite memories (`episodic_memory`, `procedural_memory`, `structural_memory`) promote repair guidance **only after verified test passage**, and log winning trajectories to JSONL (`trajectories.jsonl`) for future SFT/GRPO fine-tuning.

## Hardware Profile (This Machine)
- Inspected laptop baseline: **7.88 GB RAM**, **Intel Core i5-6200U (2 cores / 4 threads)**, **no dedicated GPU**, **Python 3.11.9**, **Git 2.50.0**.
- Because 7B+ local weights exhaust 8 GB RAM alongside Windows, CODEFORGE defaults to:
  - CPU-native SQLite+FTS5 graph indexing and deterministic AST verification locally,
  - Optional tiny `1.5B–3B` quantized models via Ollama/llama.cpp, or remote OpenAI-compatible endpoints (`OpenAICompatibleAdapter`) for medium/strong escalation tiers.
