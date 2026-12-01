# CODEFORGE Baseline Experimental Results

## Experiment 1A — Repository Retrieval on CEE-Mini (15 files, Real Measurements)

| Strategy | Mean Tokens | Token Reduction vs Seq | Mean Files Inspected | Target File Recall | Retrieval ms |
|---|---:|---:|---:|---:|---:|
| `sequential` | 1200.0 | 0.0% | 16.0 | 86.67% | 2.82 |
| `keyword` | 1111.6 | 7.4% | 11.3 | 100.00% | 3.3 |
| `structural_graph` | 524.2 | 56.3% | 6.9 | 100.00% | 3.45 |

## Experiment 1B — Repository Retrieval on CEE-Pro (43 files, Real Measurements)

| Strategy | Mean Tokens | Token Reduction vs Seq | Mean Files Inspected | Target File Recall | Retrieval ms |
|---|---:|---:|---:|---:|---:|
| `sequential` | 1191.0 | 0.0% | 44.0 | 0.00% | 1.22 |
| `keyword` | 1154.9 | 3.0% | 8.7 | 100.00% | 4.31 |
| `structural_graph` | 495.1 | 58.4% | 5.4 | 100.00% | 3.4 |

## Experiment 2 — Adaptive Routing vs Fixed Baselines

> Mode: `calibrated-simulation-with-real-execution` (real deterministic AST tools, static pruning gate, sandboxed test execution, and online bandit updates; model tiers use calibrated simulation adapters).

| Policy | Passed | Success Rate | Total Cost ($) | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Median Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `always_strong` | 10/10 | 100% | 0.013664 | 0.001366 | 1.0 | 1218.1 | 0.2445 |
| `always_small` | 8/10 | 80% | 0.001240 | 0.000155 | 1.6 | 1679.2 | 0.2609 |
| `rule` | 10/10 | 100% | 0.002455 | 0.000246 | 1.0 | 1215.6 | 0.2408 |
| `adaptive_bandit` | 10/10 | 100% | 0.004555 | 0.000456 | 1.0 | 1215.6 | 0.2455 |

## Experiment 3 — 4-Way Thesis Ablation on CEE-20 (20 Tasks)

> Small-model uplift (`codeforge_small_engine` vs `raw_small_single_pass`): **+15.0 pp**
> Cost/Success reduction (`codeforge_hybrid_router` vs `raw_strong_single_pass`): **81.3%**

| Configuration | Passed | Success Rate | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Mean Context Files |
|---|---:|---:|---:|---:|---:|---:|
| `raw_strong_single_pass` | 20/20 | 100% | 0.001990 | 1.0 | 1997.0 | 30.0 |
| `raw_small_single_pass` | 13/20 | 65% | 0.000193 | 1.0 | 1997.7 | 30.0 |
| `codeforge_small_engine` | 16/20 | 80% | 0.000175 | 1.75 | 1981.5 | 8.2 |
| `codeforge_hybrid_router` | 20/20 | 100% | 0.000372 | 1.25 | 1586.1 | 7.45 |
