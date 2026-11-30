# CODEFORGE

A coding-native adaptive intelligence system built around **persistent structural repository memory**, **zero-token deterministic AST tools**, **sub-10ms static pruning**, **sandboxed execution feedback**, **online contextual compute routing**, and **verified trajectory learning**.

## Quick Start

Run hardware diagnostics:
```powershell
python -m codeforge.cli doctor
```

Index this repository (or any target Python project) into `.codeforge/repo_graph.db`:
```powershell
python -m codeforge.cli index .
```

Run the automated test suite:
```powershell
python -m unittest discover -s tests -v
```

Run reproducible baseline scientific experiments (`Experiment 1`: Retrieval A/B/C; `Experiment 2`: Adaptive Routing vs Fixed Baselines):
```powershell
python research/run_baseline_experiments.py
```

## Run in the Cloud (Zero Local RAM / Storage Needed)
Open [notebooks/CODEFORGE_Cloud_GPU_Lab.ipynb](file:///c:/Users/HP/Downloads/new%20architecture/notebooks/CODEFORGE_Cloud_GPU_Lab.ipynb) in **Google Colab** (T4 GPU) or **Kaggle** (GPU T4 / P100) to run real open-weight models (`Qwen/Qwen2.5-Coder-1.5B-Instruct` and 4-bit `Qwen/Qwen2.5-Coder-7B-Instruct`) without loading anything onto your PC:

1. Generate the tiny cloud upload bundle (`dist/codeforge_cloud_bundle.zip`):
```powershell
python scripts/package_for_cloud.py
```
2. Open [notebooks/CODEFORGE_Cloud_GPU_Lab.ipynb](file:///c:/Users/HP/Downloads/new%20architecture/notebooks/CODEFORGE_Cloud_GPU_Lab.ipynb) in Colab, switch runtime to **T4 GPU**, and upload `dist/codeforge_cloud_bundle.zip` when prompted (or paste a GitHub repo URL).

Or run live against any OpenAI-compatible / Gemini / Transformers endpoint:
```powershell
python -m codeforge.cli exp-live --provider transformers --small-model Qwen/Qwen2.5-Coder-1.5B-Instruct --strong-model Qwen/Qwen2.5-Coder-7B-Instruct
```

## Key Components
- [codeforge/core/orchestrator.py](file:///c:/Users/HP/Downloads/new%20architecture/codeforge/core/orchestrator.py) — Bounded-rational search, static pruning, sandboxed execution, escalation, and online updates.
- [codeforge/repository/store.py](file:///c:/Users/HP/Downloads/new%20architecture/codeforge/repository/store.py) — Incremental SQLite + FTS5 structural code knowledge graph.
- [codeforge/repository/retriever.py](file:///c:/Users/HP/Downloads/new%20architecture/codeforge/repository/retriever.py) — Sequential vs Keyword FTS5 vs 2-hop Structural Graph slicer.
- [codeforge/intelligence/ast_tools.py](file:///c:/Users/HP/Downloads/new%20architecture/codeforge/intelligence/ast_tools.py) — Zero-token `tokenize`/`ast` refactoring tools.
- [codeforge/intelligence/router.py](file:///c:/Users/HP/Downloads/new%20architecture/codeforge/intelligence/router.py) — Baseline, rule-based, and online contextual bandit compute router.
- [codeforge/execution/sandbox.py](file:///c:/Users/HP/Downloads/new%20architecture/codeforge/execution/sandbox.py) — Ephemeral workspace sandbox with scrubbed environment and timeouts.
- [codeforge/evaluation/benchmark_suite.py](file:///c:/Users/HP/Downloads/new%20architecture/codeforge/evaluation/benchmark_suite.py) — Reproducible 10-task `CEE-Mini` multi-module benchmark.
