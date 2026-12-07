"""N2: overlap replication of the N1 level effect (protocol: knowledgebase.md 2.32, fixed before running).
python3 n2_overlap.py [names...] -> results/n2_overlap"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import sw_metrics as M
import e1_synthetic as E
import h5_tabular as T
import n1_natural_dups as N

warnings.filterwarnings('ignore')
SETS = {'kc2': 1063, 'breast-w': 15, 'jm1': 1053, 'mc1': 1056, 'kc1': 1067, 'blood-transfusion': 1464}   # kc1, blood: N1 sets, same measures for one table
SEEDS, OUT = 20, 'results/n2_overlap'


def rho(a, b):
    r = spearmanr(a, b).correlation
    return float(r) if np.isfinite(r) else np.nan


def run(X, y, seed):
    rng = np.random.default_rng(seed)
    X = X[:, rng.permutation(X.shape[1])]
    K = N.keys(X); idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=.5, stratify=y, random_state=seed)
    fa, fr = train_test_split(rest, test_size=.5, stratify=y[rest], random_state=seed)
    imp = SimpleImputer(strategy='median').fit(X[tr]); mu, sd = imp.transform(X[tr]).mean(0), imp.transform(X[tr]).std(0) + 1e-12
    Z = (imp.transform(X) - mu) / sd
    P = []
    for name, est, feats, nsub in E.zoo(X.shape[1], seed):
        sub = rng.choice(tr, min(nsub, len(tr)), replace=False) if nsub else tr
        f = (lambda A: A) if feats is None else (lambda A, fs=feats: A[:, fs])
        try:
            est.fit(f(Z[sub]), y[sub]); P.append(est.predict(f(Z)))
        except Exception:
            pass
    C = (np.array(P) == y[None])
    trk = set(K[tr]); seen = np.array([k in trk for k in K]); nov = fr[~seen[fr]]
    novel = C[:, nov].mean(1)
    Cf = C[:, fa]; cnt = pd.Series(K[fa]).map(pd.Series(K[fa]).value_counts()).to_numpy()
    _, wc = T.swh(Z[fa], y[fa])
    S = {'accuracy': Cf.mean(1), 'copy weight': (Cf * wc).sum(1) / wc.sum(), 'dedup': (Cf / cnt).sum(1) / (1 / cnt).sum()}
    sf = seen[fa]
    out = {'seed': seed, 'n_models': len(P), 'seen_share': float(sf.mean()), 'novel': float(novel.mean()),
           'acc_seen': float(Cf[:, sf].mean()) if sf.any() else np.nan, 'acc_new_in_test': float(Cf[:, ~sf].mean()) if (~sf).any() else np.nan,
           'neff_copy': M.n_eff(wc) / len(wc), 'neff_dedup': M.n_eff(1 / cnt) / len(cnt)}
    for k, s in S.items():
        out[f'level|{k}'] = float(s.mean()); out[f'gap|{k}'] = float(np.abs(s - novel).mean()); out[f'rho|{k}'] = rho(s, novel)
    return out


def main(names):
    os.makedirs(OUT, exist_ok=True); res = {}
    if os.path.exists(f'{OUT}/n2_summary.json'):
        res = json.load(open(f'{OUT}/n2_summary.json'))
    for ds in names:
        t0 = time.time(); X, y = T.load(SETS[ds])
        df = pd.DataFrame([run(X, y, s) for s in range(SEEDS)]); df.to_csv(f'{OUT}/{ds}_per_seed.csv', index=False)
        e = {c: float(df[c].mean()) for c in ['n_models', 'seen_share', 'novel', 'acc_seen', 'acc_new_in_test', 'neff_copy', 'neff_dedup']}
        for k in ['accuracy', 'copy weight', 'dedup']:
            e[k] = {'level': float(df[f'level|{k}'].mean()), 'gap': M.boot_ci(df[f'gap|{k}'])}
        e['gap_cut_copy'] = M.boot_ci(df['gap|accuracy'] - df['gap|copy weight'])
        e['copy_minus_dedup_gap'] = M.boot_ci(df['gap|copy weight'] - df['gap|dedup'])
        e['drho_copy'] = M.boot_ci(df['rho|copy weight'] - df['rho|accuracy']); e['drho_dedup'] = M.boot_ci(df['rho|dedup'] - df['rho|accuracy'])
        sd = e['acc_seen'] - e['acc_new_in_test']; e['seen_minus_new'] = sd
        e['L1_applies'] = bool(sd >= .05); e['L1_met'] = bool(e['gap_cut_copy'][1] > 0) if sd >= .05 else None
        e['L2_met'] = bool(abs(e['gap_cut_copy'][0]) <= .01) if sd < .05 else None
        e['L3_met'] = bool(e['copy_minus_dedup_gap'][0] <= .01); e['L4_within'] = bool(abs(e['drho_copy'][0]) <= .05)
        res[ds] = e; json.dump(res, open(f'{OUT}/n2_summary.json', 'w'), indent=1)
        print(f"{ds} ({time.time() - t0:.0f}s): {json.dumps(e)}", flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or list(SETS))
