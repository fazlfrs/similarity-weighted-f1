# N2: Overlap with the training data: kc2, breast-w, jm1, mc1 (kc1 and blood recomputed for one table)

- Research question: RQ2
- Protocol and results: `research_log.md`, section 2.32
- Expected outcomes met (Table 1 of the paper): 2 of 4
- Scripts (in `code/experiments/`): `n2_overlap.py`

| File | Size |
|---|---|
| `blood-transfusion_per_seed.csv` | 6 kB |
| `breast-w_per_seed.csv` | 6 kB |
| `jm1_per_seed.csv` | 6 kB |
| `kc1_per_seed.csv` | 6 kB |
| `kc2_per_seed.csv` | 6 kB |
| `large_log.txt` | 2 kB |
| `mc1_per_seed.csv` | 6 kB |
| `n2_summary.json` | 7 kB |

The kc1 and blood rows of `n2_summary.json` were computed afterwards with the same script, so that all six overlap sets share one table (Table 5 of the paper).
