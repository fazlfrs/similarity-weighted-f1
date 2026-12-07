"""Rerun E3a / E3b with model-level score dumps; check that the original per-seed results reproduce exactly.
Usage: python3 e4_dump.py acs | pubcov | employment | readmission | hypertension   -> results/models/<name>_models.csv"""
import os, sys
import numpy as np, pandas as pd
import e3_acs as A, e3b_covariate as B

name = sys.argv[1]; os.makedirs('results/models', exist_ok=True)
rows, recs = [], []
if name == 'acs':
    A.DUMP = rows; data = {st: A.load_state(st) for st in [A.SOURCE] + A.TARGETS}
    for s in range(20): recs += A.run_seed(s, data)
    old = pd.read_csv('results/e3/e3_per_seed.csv')
else:
    B.DUMP = rows; X, y, ood, num, cat = B.load_task(name)
    for s in range(20): recs += B.run_seed(s, X, y, ood, num, cat)
    old = pd.read_csv(f'results/e3b/e3b_{name}_per_seed.csv')
new = pd.DataFrame(recs)
cols = [c for c in old.columns if c.startswith('prho_sw') or c == 'rho_acc']
diff = float(np.nanmax(np.abs(new[cols].to_numpy(float) - old[cols].to_numpy(float))))
pd.DataFrame(rows).to_csv(f'results/models/{name}_models.csv', index=False)
print(f'{name}: {len(rows)} model rows; max |difference| vs original run = {diff:.2e}')
