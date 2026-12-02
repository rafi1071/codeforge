# CODEFORGE 4-Way Thesis Ablation (`cee_20`)

> Mode: `calibrated-simulation-with-real-execution` · Tasks: `20`
> Small-model accuracy uplift (`codeforge_small_engine` vs `raw_small_single_pass`): **+15.0 pp**
> Cost/Success reduction (`codeforge_hybrid_router` vs `raw_strong_single_pass`): **85.1%**

| Configuration | Passed | Success Rate | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Mean Context Files |
|---|---:|---:|---:|---:|---:|---:|
| `raw_strong_single_pass` | 20/20 | 100% | $0.001990 | 1.0 | 1997.0 | 30.0 |
| `raw_small_single_pass` | 13/20 | 65% | $0.000192 | 1.0 | 1997.2 | 30.0 |
| `codeforge_small_engine` | 16/20 | 80% | $0.000167 | 1.75 | 1861.5 | 7.1 |
| `codeforge_hybrid_router` | 20/20 | 100% | $0.000297 | 1.75 | 2079.2 | 7.7 |
