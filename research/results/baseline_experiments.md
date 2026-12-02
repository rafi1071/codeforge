# CODEFORGE Baseline Experimental Results

## Experiment 1A — Repository Retrieval on CEE-Mini (15 files, Real Measurements)

| Strategy | Mean Tokens | Token Reduction vs Seq | Mean Files Inspected | Target File Recall | Retrieval ms |
|---|---:|---:|---:|---:|---:|
| `sequential` | 1200.0 | 0.0% | 16.0 | 86.67% | 2.7 |
| `keyword` | 1111.6 | 7.4% | 11.3 | 100.00% | 2.95 |
| `structural_graph` | 524.2 | 56.3% | 6.9 | 100.00% | 3.1 |

## Experiment 1B — Repository Retrieval on CEE-Pro (43 files, Real Measurements)

| Strategy | Mean Tokens | Token Reduction vs Seq | Mean Files Inspected | Target File Recall | Retrieval ms |
|---|---:|---:|---:|---:|---:|
| `sequential` | 1191.0 | 0.0% | 44.0 | 0.00% | 1.2 |
| `keyword` | 1154.9 | 3.0% | 8.7 | 100.00% | 4.15 |
| `structural_graph` | 495.1 | 58.4% | 5.4 | 100.00% | 3.36 |

## Experiment 2 — Adaptive Routing vs Fixed Baselines

> Mode: `calibrated-simulation-with-real-execution` (real deterministic AST tools, static pruning gate, sandboxed test execution, and online bandit updates; model tiers use calibrated simulation adapters).

| Policy | Passed | Success Rate | Total Cost ($) | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Median Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `always_strong` | 10/10 | 100% | 0.013171 | 0.001317 | 1.0 | 1156.7 | 0.236 |
| `always_small` | 8/10 | 80% | 0.001238 | 0.000155 | 1.6 | 1680.4 | 0.2492 |
| `rule` | 10/10 | 100% | 0.002363 | 0.000236 | 1.5 | 1807.4 | 0.2917 |
| `adaptive_bandit` | 10/10 | 100% | 0.004387 | 0.000439 | 1.0 | 1034.6 | 0.2612 |

## Experiment 3 — 4-Way Thesis Ablation on CEE-20 (20 Tasks)

> Small-model uplift (`codeforge_small_engine` vs `raw_small_single_pass`): **+15.0 pp**
> Cost/Success reduction (`codeforge_hybrid_router` vs `raw_strong_single_pass`): **85.1%**

| Configuration | Passed | Success Rate | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Mean Context Files |
|---|---:|---:|---:|---:|---:|---:|
| `raw_strong_single_pass` | 20/20 | 100% | 0.001990 | 1.0 | 1997.0 | 30.0 |
| `raw_small_single_pass` | 13/20 | 65% | 0.000192 | 1.0 | 1997.2 | 30.0 |
| `codeforge_small_engine` | 16/20 | 80% | 0.000167 | 1.75 | 1861.5 | 7.1 |
| `codeforge_hybrid_router` | 20/20 | 100% | 0.000297 | 1.75 | 2079.2 | 7.7 |
