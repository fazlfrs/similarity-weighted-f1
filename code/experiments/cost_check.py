"""Cost of the SW weights (exploratory, KB log 2026-12-07): exact blockwise O(n^2) weights vs a radius search that ignores pairs
more than five widths apart (each ignored term < exp(-12.5) = 3.7e-6). Data: all 10,885 rows of jm1, standardised.
python3 cost_check.py"""
import time, numpy as np
from scipy.spatial.distance import pdist
from sklearn.impute import SimpleImputer
from sklearn.neighbors import BallTree
import h5_tabular as T

X, _ = T.load(1053)
Z = SimpleImputer(strategy='median').fit_transform(X); Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
n = len(Z)
t0 = time.time(); med = float(np.median(pdist(Z))); t_med = time.time() - t0
sig = .02 * med
t0 = time.time(); S = np.zeros(n)
for a in range(0, n, 2000):
    B = Z[a:a + 2000]; D2 = (B * B).sum(1)[:, None] + (Z * Z).sum(1)[None] - 2 * B @ Z.T
    S[a:a + 2000] = np.exp(-np.maximum(D2, 0) / (2 * sig * sig)).sum(1)
w_exact = 1 / S; t_exact = time.time() - t0
t0 = time.time(); tree = BallTree(Z); ind, dist = tree.query_radius(Z, r=5 * sig, return_distance=True)
w_rad = 1 / np.array([np.exp(-d ** 2 / (2 * sig * sig)).sum() for d in dist]); t_rad = time.time() - t0
print(f'n {n}, d {Z.shape[1]}; median distance {t_med:.1f}s; exact weights {t_exact:.1f}s; radius search {t_rad:.1f}s; '
      f'max |w_exact - w_radius| {np.abs(w_exact - w_rad).max():.2e}; mean neighbours within 5 widths {np.mean([len(i) for i in ind]):.1f}')
