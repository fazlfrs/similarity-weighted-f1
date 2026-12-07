"""N1: natural exact duplicates (protocol: knowledgebase.md 2.28, fixed before running).
Does SW-H on the familiar test predict model ranking on new cases (fresh items whose features are not in train) better than accuracy?
python3 n1_natural_dups.py -> results/n1_dups"""
import json, os, time, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import sw_metrics as M
import e1_synthetic as E
import h5_tabular as T

warnings.filterwarnings('ignore')
SETS = {'kc1': 1067, 'blood-transfusion': 1464, 'qsar-biodeg': 1494, 'ozone-level-8hr': 1487}
TEST_SETS = ['kc1', 'blood-transfusion']
SEEDS, OUT = 20, 'results/n1_dups'


def keys(X):
    return np.array([hash(tuple(r)) for r in np.nan_to_num(X, nan=-9e9)])


def rho(a, b):
    r = spearmanr(a, b).correlation
    return float(r) if np.isfinite(r) else np.nan


def run(X, y, seed):
    rng = np.random.default_rng(seed)
    X = X[:, rng.permutation(X.shape[1])]
    K = keys(X); idx = np.arange(len(y))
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
    P = np.array(P); C = (P == y[None])                                   # (models, all rows) correct
    trk = set(K[tr]); seen = np.array([k in trk for k in K])
    nov = fr[~seen[fr]]
    targets = {'novel': C[:, nov].mean(1), 'fresh': C[:, fr].mean(1)}
    yf, Zf, Cf = y[fa], Z[fa], C[:, fa]
    cnt = pd.Series(K[fa]).map(pd.Series(K[fa]).value_counts()).to_numpy()
    v, wc = T.swh(Zf, yf)
    W = {'SW-H': v, 'copy weight': wc, 'plain SW': M.weights_from_sim(M.gaussian_sim(Zf, .4)), 'dedup oracle': 1.0 / cnt}
    S = {'accuracy': Cf.mean(1), **{k: (Cf * w).sum(1) / w.sum() for k, w in W.items()},
         'train-dedup oracle': Cf[:, ~seen[fa]].mean(1)}
    r = dict(seed=seed, n_models=len(P), n_familiar=len(fa), n_fresh=len(fr), n_novel=len(nov),
             familiar_seen_share=float(seen[fa].mean()), dup_share=float((cnt > 1).mean()),
             neff_swh=M.n_eff(v) / len(v), acc_novel_mean=float(targets['novel'].mean()), acc_seen_mean=float(C[:, fr[seen[fr]]].mean()) if seen[fr].any() else np.nan)
    for k, s in S.items():
        r[f'tau_dedup|{k}'] = M.kendall(S['dedup oracle'], s)
        for t, o in targets.items():
            r[f'rho_{t}|{k}'] = rho(s, o)
    return r


def main():
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); rows = []
    for ds, i in SETS.items():
        X, y = T.load(i)
        for s in range(SEEDS):
            r = run(X, y, s); r['dataset'] = ds; rows.append(r)
        print(f'{ds} done ({time.time() - t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows); df.to_csv(f'{OUT}/n1_per_seed.csv', index=False)
    scores = ['SW-H', 'copy weight', 'plain SW', 'dedup oracle', 'train-dedup oracle']
    for k in scores:
        for t in ['novel', 'fresh']:
            df[f'd_{t}|{k}'] = df[f'rho_{t}|{k}'] - df[f'rho_{t}|accuracy']
        df[f'dtau|{k}'] = df[f'tau_dedup|{k}'] - df['tau_dedup|accuracy']
    S = {'per_dataset': {}}
    for ds, g in df.groupby('dataset'):
        e = {c: float(g[c].mean()) for c in ['n_novel', 'familiar_seen_share', 'dup_share', 'neff_swh', 'acc_novel_mean', 'acc_seen_mean']}
        e['tau_acc_dedup'] = M.boot_ci(g['tau_dedup|accuracy'])
        e['rho_acc'] = {t: float(g[f'rho_{t}|accuracy'].mean()) for t in ['novel', 'fresh']}
        for k in scores:
            e[k] = {'dtau_dedup': M.boot_ci(g[f'dtau|{k}']), 'd_novel': M.boot_ci(g[f'd_novel|{k}']), 'd_fresh': M.boot_ci(g[f'd_fresh|{k}'])}
        S['per_dataset'][ds] = e
    pool = df[df.dataset.isin(TEST_SETS)].groupby('seed')
    S['pooled'] = {k: {t: M.boot_ci(pool[f'd_{t}|{k}'].mean()) for t in ['novel', 'fresh']} for k in scores}
    pd_ = S['per_dataset']
    S['predictions'] = dict(
        D0={ds: bool(pd_[ds]['tau_acc_dedup'][0] < .95) for ds in TEST_SETS},
        D1={ds: bool(pd_[ds]['SW-H']['dtau_dedup'][1] > 0) for ds in TEST_SETS},
        D2=bool(S['pooled']['SW-H']['novel'][1] > 0),
        D3=bool(S['pooled']['dedup oracle']['novel'][1] > 0),
        D4_reported=S['pooled']['SW-H']['fresh'])
    json.dump(S, open(f'{OUT}/n1_summary.json', 'w'), indent=1)
    f = lambda v: f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'
    for ds, e in pd_.items():
        print(f"\n{ds}: novel/seed {e['n_novel']:.0f}, familiar seen-in-train {e['familiar_seen_share']:.2f}, dup share {e['dup_share']:.2f}, N_eff/n SW-H {e['neff_swh']:.2f}"
              f"\n  mean acc novel {e['acc_novel_mean']:.3f} seen {e['acc_seen_mean']:.3f}; tau(acc, dedup) {f(e['tau_acc_dedup'])}; rho(acc) novel {e['rho_acc']['novel']:.3f} fresh {e['rho_acc']['fresh']:.3f}")
        for k in scores:
            print(f"  {k:19s} dtau_dedup {f(e[k]['dtau_dedup'])}  d_novel {f(e[k]['d_novel'])}  d_fresh {f(e[k]['d_fresh'])}")
    print('\npooled kc1+blood:'); [print(f"  {k:19s} novel {f(v['novel'])}  fresh {f(v['fresh'])}") for k, v in S['pooled'].items()]
    print('\npredictions:', S['predictions'], f'\ntotal {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
