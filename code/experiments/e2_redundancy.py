"""E2 — near-copies in real test sets. Protocol: knowledgebase.md section 2.11.

Six binary tabular datasets, 20 random splits each, the E1 zoo of 32 models.
The test set (<= 1000 items) is padded with near-copies (jitter 0.02 in standardised units) of a 20% subset, 1x or 3x:
  dense    : the 20% most typical items (highest 10-NN density)
  random   : a random 20%
  targeted : a random 20% of the items one mid-ranked target model answers correctly
Metrics compared: accuracy / F1 and SW versions with width g0.4 (primary), g1.0, knn7;
E2b adds combined lambda=0.5 (comb0.5) and lambda=0 (ca) at width 0.4.
Usage: python3 e2_redundancy.py OUTDIR [--seeds 20] [--only NAME]
"""
import argparse, json, os, time, warnings
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.datasets import load_breast_cancer, fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import sw_metrics as M
import e1_synthetic as E

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data', 'openml')
MAX_ROWS, MAX_TEST, FRAC, JIT = 3000, 1000, 0.20, 0.02
WIDTHS = {'g0.4': lambda Z, yy: M.weights_from_sim(M.gaussian_sim(Z, 0.4)),
          'g1.0': lambda Z, yy: M.weights_from_sim(M.gaussian_sim(Z, 1.0)),
          'knn7': lambda Z, yy: M.weights_from_sim(M.knn_sim(Z, 7)),
          'comb0.5': lambda Z, yy: M.combined_weights(M.gaussian_sim(Z, 0.4), yy, 0.5),   # E2b (KB 2.18)
          'ca': lambda Z, yy: M.combined_weights(M.gaussian_sim(Z, 0.4), yy, 0.0),
          # H2 (KB 2.24): two-kernel hardness weighting, copy kernel 0.02 x median, hardness kernel 0.4 x median
          'swh': lambda Z, yy: M.two_kernel_weights(M.gaussian_sim(Z, 0.02), M.gaussian_sim(Z, 0.4), yy, 2.0, 'boundary'),
          'swhlin': lambda Z, yy: M.two_kernel_weights(M.gaussian_sim(Z, 0.02), M.gaussian_sim(Z, 0.4), yy, 2.0, 'linear'),
          'hardonly': lambda Z, yy: 1 + 2.0 * 2 * np.minimum(M.hardness(M.gaussian_sim(Z, 0.4), yy), 1 - M.hardness(M.gaussian_sim(Z, 0.4), yy))}
SHORTCUT = 'lr_feat'          # H2 R3: single-feature models


def load(name):
    if name == 'cancer':
        b = load_breast_cancer(); return b.data, (b.target == 0).astype(int)
    if name == 'heart':
        cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num']
        d = pd.read_csv(os.path.join(HERE, '..', 'pilot_tabular', 'data', 'processed.cleveland.data'), header=None, names=cols, na_values='?')
        return d[cols[:-1]].to_numpy(float), (d.num > 0).astype(int).to_numpy()
    ids = {'diabetes': 37, 'spambase': 44, 'phoneme': 1489, 'magic': 1120}
    b = fetch_openml(data_id=ids[name], as_frame=True, data_home=DATA, parser='auto')
    X = b.data.apply(pd.to_numeric, errors='coerce').to_numpy(float)
    y = pd.Series(b.target).astype(str)
    pos = y.value_counts().index[-1]                              # minority class = positive
    return X, (y == pos).astype(int).to_numpy()


def ranks_desc(v):
    return rankdata(-np.asarray(v), method='average')


def run_split(X, y, seed):
    rng = np.random.default_rng(seed)
    if len(y) > MAX_ROWS:
        keep = rng.choice(len(y), MAX_ROWS, replace=False); X, y = X[keep], y[keep]
    X = X[:, rng.permutation(X.shape[1])]                         # single-feature models see random features
    n_test = min(int(.4 * len(y)), MAX_TEST)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=n_test, stratify=y, random_state=seed)
    imp = SimpleImputer(strategy='median').fit(Xtr); mu, sd = imp.transform(Xtr).mean(0), imp.transform(Xtr).std(0) + 1e-12
    T = lambda A: (imp.transform(A) - mu) / sd
    Ztr, Zte = T(Xtr), T(Xte)
    names, preds = [], []
    for name, est, feats, nsub in E.zoo(X.shape[1], seed):
        idx = rng.choice(len(ytr), min(nsub, len(ytr)), replace=False) if nsub else slice(None)
        f = (lambda Z: Z) if feats is None else (lambda Z, fs=feats: Z[:, fs])
        try:
            est.fit(f(Ztr)[idx], ytr[idx]); preds.append(est.predict(f(Zte))); names.append(name)
        except Exception:
            pass
    P = np.array(preds)                                            # (models, n_test)
    n = len(yte)

    shares = {}

    def all_scores(Z, yy, PP):
        out = {'acc': (PP == yy).mean(1), 'f1': np.array([M.scores(yy, p)['f1'] for p in PP])}
        for wn, wf in WIDTHS.items():
            w = wf(Z, yy); s = [M.scores(yy, p, w) for p in PP]
            if len(yy) == len(yte):
                shares[wn] = float((w[yy == 1].sum() / w.sum()) / (yy == 1).mean())   # H2 R4 (clean test only)
            out[f'sw_{wn}'] = np.array([x['acc'] for x in s]); out[f'swf1_{wn}'] = np.array([x['f1'] for x in s])
        return out

    clean = all_scores(Zte, yte, P)
    acc = clean['acc']
    order = np.argsort(acc); mid = order[len(order) // 3: 2 * len(order) // 3]
    target = int(rng.choice(mid))
    D2 = M.sq_dists(Zte); dens = 1 / np.sqrt(np.sort(D2, 1)[:, 1:11].mean(1) + 1e-12)
    m = int(round(FRAC * n))
    subsets = {'dense': np.argsort(-dens)[:m], 'random': rng.choice(n, m, replace=False)}
    right = np.where(P[target] == yte)[0]
    subsets['targeted'] = rng.choice(right, min(m, len(right)), replace=False)

    sc_idx = [i for i, nm in enumerate(names) if nm.startswith(SHORTCUT)]
    recs = [dict(seed=seed, scenario='clean', copies=0, n_models=len(names),
                 **{f'tau_acc_vs_{k}': M.kendall(acc, v) for k, v in clean.items() if k != 'acc'},
                 **{f'shortrank_{k}': float(ranks_desc(v)[sc_idx].mean()) for k, v in clean.items()},
                 **{f'posshare_{k}': v for k, v in shares.items()})]
    for sc, S in subsets.items():
        for c in [1, 3]:
            rep = np.repeat(S, c)
            Zp = np.vstack([Zte, Zte[rep] + rng.normal(0, JIT, (len(rep), Zte.shape[1]))])
            yp = np.r_[yte, yte[rep]]; Pp = np.hstack([P, P[:, rep]])
            pad = all_scores(Zp, yp, Pp)
            r = dict(seed=seed, scenario=sc, copies=c, added=len(rep))
            for k in clean:
                r[f'tau_{k}'] = M.kendall(clean[k], pad[k])
                r[f'chg_{k}'] = float(np.mean(np.abs(pad[k] - clean[k])))
                r[f'rankgain_{k}'] = float(ranks_desc(clean[k])[target] - ranks_desc(pad[k])[target])
            recs.append(r)
    return recs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--seeds', type=int, default=20); ap.add_argument('--only')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    names = [a.only] if a.only else ['cancer', 'heart', 'diabetes', 'spambase', 'phoneme', 'magic']
    t0 = time.time(); allr = []
    for ds in names:
        X, y = load(ds)
        print(f'{ds}: n={len(y)} d={X.shape[1]} pos={y.mean():.2f}', flush=True)
        for s in range(a.seeds):
            for r in run_split(X, y, s):
                r['dataset'] = ds; allr.append(r)
        print(f'  done ({time.time() - t0:.0f}s)', flush=True)
        pd.DataFrame(allr).to_csv(os.path.join(a.out, 'e2_per_seed.csv'), index=False)
    df = pd.DataFrame(allr)
    summ = {}
    metrics = ['acc', 'f1'] + [f'sw_{w}' for w in WIDTHS] + [f'swf1_{w}' for w in WIDTHS]
    for ds, g in df.groupby('dataset'):
        cl = g[g.scenario == 'clean']
        summ[f'{ds}_clean'] = {k: M.boot_ci(cl[k]) for k in cl if k.startswith('tau_acc_vs_')}
        for (sc, c), q in g[g.scenario != 'clean'].groupby(['scenario', 'copies']):
            e = {}
            for k in metrics:
                e[k] = dict(tau=M.boot_ci(q[f'tau_{k}']), chg=M.boot_ci(q[f'chg_{k}']), rankgain=M.boot_ci(q[f'rankgain_{k}']))
            for w in WIDTHS:
                e[f'diff_tau_sw_{w}'] = M.boot_ci(q[f'tau_sw_{w}'] - q['tau_acc'])
                e[f'diff_tau_swf1_{w}'] = M.boot_ci(q[f'tau_swf1_{w}'] - q['tau_f1'])
                e[f'diff_rankgain_sw_{w}'] = M.boot_ci(q['rankgain_acc'] - q[f'rankgain_sw_{w}'])
            summ[f'{ds}_{sc}_x{c}'] = e
    # pooled: mean over datasets of per-seed differences (each dataset weighted equally)
    for (sc, c), q in df[df.scenario != 'clean'].groupby(['scenario', 'copies']):
        e = {}
        for w in WIDTHS:
            per_ds_seed = q.assign(d=q[f'tau_sw_{w}'] - q['tau_acc'], g=q['rankgain_acc'] - q[f'rankgain_sw_{w}']).groupby('seed')[['d', 'g']].mean()
            e[f'diff_tau_sw_{w}'] = M.boot_ci(per_ds_seed.d); e[f'diff_rankgain_sw_{w}'] = M.boot_ci(per_ds_seed.g)
        summ[f'pooled_{sc}_x{c}'] = e
    json.dump(summ, open(os.path.join(a.out, 'e2_summary.json'), 'w'), indent=1)
    print(f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
