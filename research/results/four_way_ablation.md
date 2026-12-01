# CODEFORGE 4-Way Thesis Ablation (`cee_20`)

> Mode: `calibrated-simulation-with-real-execution` · Tasks: `20`
> Small-model accuracy uplift (`codeforge_small_engine` vs `raw_small_single_pass`): **+15.0 pp**
> Cost/Success reduction (`codeforge_hybrid_router` vs `raw_strong_single_pass`): **87.5%**

| Configuration | Passed | Success Rate | Cost / Success ($C_{task}$) | Mean Calls | Mean In Tokens | Mean Context Files |
|---|---:|---:|---:|---:|---:|---:|
| `raw_strong_single_pass` | 20/20 | 100% | $0.001973 | 1.0 | 1975.8 | 29.0 |
| `raw_small_single_pass` | 13/20 | 65% | $0.000191 | 1.0 | 1975.8 | 29.0 |
| `codeforge_small_engine` | 16/20 | 80% | $0.000132 | 1.9 | 1207.7 | 6.15 |
| `codeforge_hybrid_router` | 20/20 | 100% | $0.000247 | 1.25 | 884.6 | 6.15 |
