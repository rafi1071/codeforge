# CODEFORGE 4-Way Thesis Ablation (`cee_20`)

> Mode: `calibrated-simulation-with-real-execution` · Tasks: `20`
> Small-model accuracy uplift (`codeforge_small_engine` vs `raw_small_single_pass`): **+15.0 pp**
> Cost/Success reduction (`codeforge_hybrid_router` vs `raw_strong_single_pass`): **81.3%**

| Configuration | Passed | Success Rate | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Mean Context Files |
|---|---:|---:|---:|---:|---:|---:|
| `raw_strong_single_pass` | 20/20 | 100% | $0.001990 | 1.0 | 1997.0 | 30.0 |
| `raw_small_single_pass` | 13/20 | 65% | $0.000193 | 1.0 | 1997.7 | 30.0 |
| `codeforge_small_engine` | 16/20 | 80% | $0.000175 | 1.75 | 1981.5 | 8.2 |
| `codeforge_hybrid_router` | 20/20 | 100% | $0.000372 | 1.25 | 1586.1 | 7.45 |
