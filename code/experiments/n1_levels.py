"""N1 levels (exploratory, after N1): how far each score on the familiar test sits from accuracy on new cases.
Same splits, models and scores as n1_natural_dups.py. python3 n1_levels.py -> results/n1_dups/n1_levels.json"""
import json, warnings
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import sw_metrics as M
import e1_synthetic as E
import h5_tabular as T
import n1_natural_dups as N

warnings.filterwarnings('ignore')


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
    out = {'seed': seed, 'novel': float(novel.mean()), 'neff_copy': M.n_eff(wc) / len(wc), 'neff_dedup': M.n_eff(1 / cnt) / len(cnt)}
    for k, s in S.items():
        out[f'level|{k}'] = float(s.mean()); out[f'gap|{k}'] = float(np.abs(s - novel).mean())
    return out


def main():
    res = {}
    for ds, i in N.SETS.items():
        X, y = T.load(i); df = pd.DataFrame([run(X, y, s) for s in range(N.SEEDS)])
        e = {'novel_acc': float(df.novel.mean()), 'neff_copy': float(df.neff_copy.mean()), 'neff_dedup': float(df.neff_dedup.mean())}
        for k in ['accuracy', 'copy weight', 'dedup']:
            e[k] = {'level': float(df[f'level|{k}'].mean()), 'gap_to_new_cases': M.boot_ci(df[f'gap|{k}'])}
        e['gap_cut_copy'] = M.boot_ci(df['gap|accuracy'] - df['gap|copy weight'])
        res[ds] = e; print(ds, json.dumps(e), flush=True)
    json.dump(res, open('results/n1_dups/n1_levels.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
