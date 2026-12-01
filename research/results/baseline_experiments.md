# CODEFORGE Baseline Experimental Results

## Experiment 1A — Repository Retrieval on CEE-Mini (15 files, Real Measurements)

| Strategy | Mean Tokens | Token Reduction vs Seq | Mean Files Inspected | Target File Recall | Retrieval ms |
|---|---:|---:|---:|---:|---:|
| `sequential` | 1200.0 | 0.0% | 16.0 | 86.67% | 3.53 |
| `keyword` | 1111.6 | 7.4% | 11.3 | 100.00% | 3.71 |
| `structural_graph` | 524.2 | 56.3% | 6.9 | 100.00% | 3.78 |

## Experiment 1B — Repository Retrieval on CEE-Pro (43 files, Real Measurements)

| Strategy | Mean Tokens | Token Reduction vs Seq | Mean Files Inspected | Target File Recall | Retrieval ms |
|---|---:|---:|---:|---:|---:|
| `sequential` | 1191.0 | 0.0% | 44.0 | 0.00% | 1.23 |
| `keyword` | 1154.9 | 3.0% | 8.7 | 100.00% | 4.04 |
| `structural_graph` | 495.1 | 58.4% | 5.4 | 100.00% | 3.34 |

## Experiment 2 — Adaptive Routing vs Fixed Baselines

> Mode: `calibrated-simulation-with-real-execution` (real deterministic AST tools, static pruning gate, sandboxed test execution, and online bandit updates; model tiers use calibrated simulation adapters).

| Policy | Passed | Success Rate | Total Cost ($) | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Median Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `always_strong` | 10/10 | 100% | 0.012594 | 0.001259 | 1.0 | 1084.4 | 0.2394 |
| `always_small` | 8/10 | 80% | 0.001062 | 0.000133 | 1.6 | 1322.1 | 0.2435 |
| `rule` | 10/10 | 100% | 0.002087 | 0.000209 | 1.0 | 969.8 | 0.2723 |
| `adaptive_bandit` | 10/10 | 100% | 0.004097 | 0.000410 | 1.0 | 969.8 | 0.2356 |

## Experiment 3 — 4-Way Thesis Ablation on CEE-20 (20 Tasks)

> Small-model uplift (`codeforge_small_engine` vs `raw_small_single_pass`): **+15.0 pp**
> Cost/Success reduction (`codeforge_hybrid_router` vs `raw_strong_single_pass`): **84.4%**

| Configuration | Passed | Success Rate | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Mean Context Files |
|---|---:|---:|---:|---:|---:|---:|
| `raw_strong_single_pass` | 20/20 | 100% | 0.001930 | 1.0 | 1922.7 | 30.0 |
| `raw_small_single_pass` | 13/20 | 65% | 0.000187 | 1.0 | 1922.7 | 30.0 |
| `codeforge_small_engine` | 16/20 | 80% | 0.000144 | 1.75 | 1494.3 | 6.15 |
| `codeforge_hybrid_router` | 20/20 | 100% | 0.000302 | 1.25 | 1210.0 | 6.15 |
