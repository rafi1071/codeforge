# CODEFORGE Baseline Experimental Results

## Experiment 1A — Repository Retrieval on CEE-Mini (15 files, Real Measurements)

| Strategy | Mean Tokens | Token Reduction vs Seq | Mean Files Inspected | Target File Recall | Retrieval ms |
|---|---:|---:|---:|---:|---:|
| `sequential` | 1200.0 | 0.0% | 15.0 | 86.67% | 3.23 |
| `keyword` | 1111.6 | 7.4% | 11.3 | 100.00% | 5.38 |
| `structural_graph` | 524.2 | 56.3% | 6.9 | 100.00% | 4.6 |

## Experiment 1B — Repository Retrieval on CEE-Pro (43 files, Real Measurements)

| Strategy | Mean Tokens | Token Reduction vs Seq | Mean Files Inspected | Target File Recall | Retrieval ms |
|---|---:|---:|---:|---:|---:|
| `sequential` | 1191.0 | 0.0% | 43.0 | 0.00% | 1.48 |
| `keyword` | 1154.9 | 3.0% | 8.7 | 100.00% | 5.76 |
| `structural_graph` | 495.1 | 58.4% | 5.4 | 100.00% | 4.12 |

## Experiment 2 — Adaptive Routing vs Fixed Baselines

> Mode: `calibrated-simulation-with-real-execution` (real deterministic AST tools, static pruning gate, sandboxed test execution, and online bandit updates; model tiers use calibrated simulation adapters).

| Policy | Passed | Success Rate | Total Cost ($) | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Median Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `always_strong` | 10/10 | 100% | 0.010591 | 0.001059 | 1.0 | 833.9 | 0.3328 |
| `always_small` | 8/10 | 80% | 0.000954 | 0.000119 | 1.6 | 1103.4 | 0.3166 |
| `rule` | 10/10 | 100% | 0.001804 | 0.000180 | 1.0 | 780.0 | 0.2798 |
| `adaptive_bandit` | 10/10 | 100% | 0.003487 | 0.000349 | 1.0 | 780.0 | 0.2514 |

## Experiment 3 — 4-Way Thesis Ablation on CEE-20 (20 Tasks)

> Small-model uplift (`codeforge_small_engine` vs `raw_small_single_pass`): **+15.0 pp**
> Cost/Success reduction (`codeforge_hybrid_router` vs `raw_strong_single_pass`): **87.5%**

| Configuration | Passed | Success Rate | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Mean Context Files |
|---|---:|---:|---:|---:|---:|---:|
| `raw_strong_single_pass` | 20/20 | 100% | 0.001973 | 1.0 | 1975.8 | 29.0 |
| `raw_small_single_pass` | 13/20 | 65% | 0.000191 | 1.0 | 1975.8 | 29.0 |
| `codeforge_small_engine` | 16/20 | 80% | 0.000132 | 1.9 | 1207.7 | 6.15 |
| `codeforge_hybrid_router` | 20/20 | 100% | 0.000247 | 1.25 | 884.6 | 6.15 |
