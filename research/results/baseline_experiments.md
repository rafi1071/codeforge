# CODEFORGE Baseline Experimental Results

## Experiment 1A — Repository Retrieval on CEE-Mini (15 files, Real Measurements)

| Strategy | Mean Tokens | Token Reduction vs Seq | Mean Files Inspected | Target File Recall | Retrieval ms |
|---|---:|---:|---:|---:|---:|
| `sequential` | 1200.0 | 0.0% | 15.0 | 86.67% | 3.95 |
| `keyword` | 1111.6 | 7.4% | 11.3 | 100.00% | 5.55 |
| `structural_graph` | 524.2 | 56.3% | 6.9 | 100.00% | 5.97 |

## Experiment 1B — Repository Retrieval on CEE-Pro (43 files, Real Measurements)

| Strategy | Mean Tokens | Token Reduction vs Seq | Mean Files Inspected | Target File Recall | Retrieval ms |
|---|---:|---:|---:|---:|---:|
| `sequential` | 1191.0 | 0.0% | 43.0 | 0.00% | 1.65 |
| `keyword` | 1154.9 | 3.0% | 8.7 | 100.00% | 5.6 |
| `structural_graph` | 495.1 | 58.4% | 5.4 | 100.00% | 4.66 |

## Experiment 2 — Adaptive Routing vs Fixed Baselines

> Mode: `calibrated-simulation-with-real-execution` (real deterministic AST tools, static pruning gate, sandboxed test execution, and online bandit updates; model tiers use calibrated simulation adapters).

| Policy | Passed | Success Rate | Total Cost ($) | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Median Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `always_strong` | 10/10 | 100% | 0.013020 | 0.001302 | 1.0 | 1137.6 | 0.2769 |
| `always_small` | 8/10 | 80% | 0.001102 | 0.000138 | 1.6 | 1407.0 | 0.2716 |
| `rule` | 10/10 | 100% | 0.002169 | 0.000217 | 1.0 | 1022.9 | 0.3192 |
| `adaptive_bandit` | 10/10 | 100% | 0.004246 | 0.000425 | 1.0 | 1022.9 | 0.2856 |

## Experiment 3 — 4-Way Thesis Ablation on CEE-20 (20 Tasks)

> Small-model uplift (`codeforge_small_engine` vs `raw_small_single_pass`): **+15.0 pp**
> Cost/Success reduction (`codeforge_hybrid_router` vs `raw_strong_single_pass`): **84.1%**

| Configuration | Passed | Success Rate | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Mean Context Files |
|---|---:|---:|---:|---:|---:|---:|
| `raw_strong_single_pass` | 20/20 | 100% | 0.001973 | 1.0 | 1975.8 | 29.0 |
| `raw_small_single_pass` | 13/20 | 65% | 0.000191 | 1.0 | 1975.8 | 29.0 |
| `codeforge_small_engine` | 16/20 | 80% | 0.000165 | 1.9 | 1739.0 | 6.15 |
| `codeforge_hybrid_router` | 20/20 | 100% | 0.000314 | 1.25 | 1276.5 | 6.15 |
