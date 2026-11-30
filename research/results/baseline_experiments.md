# CODEFORGE Baseline Experimental Results

## Experiment 1 — Repository Retrieval (Real AST/SQLite/FTS5 Measurements on CEE-Mini)

| Strategy | Mean Tokens | Token Reduction vs Seq | Mean Files Inspected | Target File Recall | Retrieval ms |
|---|---:|---:|---:|---:|---:|
| `sequential` | 1200.0 | 0.0% | 15.0 | 86.67% | 3.36 |
| `keyword` | 1111.6 | 7.4% | 11.3 | 100.00% | 5.31 |
| `structural_graph` | 524.2 | 56.3% | 6.9 | 100.00% | 4.76 |

## Experiment 2 — Adaptive Routing vs Fixed Baselines

> Mode: `calibrated-simulation-with-real-execution` (real deterministic AST tools, static pruning gate, sandboxed test execution, and online bandit updates; model tiers use calibrated simulation adapters).

| Policy | Passed | Success Rate | Total Cost ($) | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Median Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `always_strong` | 10/10 | 100% | 0.010053 | 0.001005 | 1.0 | 766.9 | 0.2597 |
| `always_small` | 8/10 | 80% | 0.000901 | 0.000113 | 1.6 | 996.2 | 0.3417 |
| `rule` | 10/10 | 100% | 0.001702 | 0.000170 | 1.0 | 713.0 | 0.2625 |
| `adaptive_bandit` | 10/10 | 100% | 0.003300 | 0.000330 | 1.0 | 713.0 | 0.2334 |
