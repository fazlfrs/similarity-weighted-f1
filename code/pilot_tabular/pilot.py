"""SW-accuracy pilot on binary tabular data. Protocol fixed in knowledgebase.md section 2.8 before the first run.

Usage (from this folder):  python3 pilot.py
Writes results/summary.json, results/curves.csv, results/per_repeat.csv and results/delta_rho.png
"""
import json, os, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results'); os.makedirs(OUT, exist_ok=True)
R = 20
MULTS = np.geomspace(0.03, 30, 25)

# ---------------------------------------------------------------- data
def load_heart():
    cols = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal','num']
    keep = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak']
    sites = {}
    for s in ['cleveland','hungarian','va','switzerland']:
        d = pd.read_csv(os.path.join(HERE, 'data', f'processed.{s}.data'), header=None, names=cols, na_values='?')
        d.loc[d.chol == 0, 'chol'] = np.nan
        d.loc[d.trestbps == 0, 'trestbps'] = np.nan
        X = d[keep].copy()
        for c, vals in [('cp', [1,2,3,4]), ('restecg', [0,1,2])]:
            for v in vals:
                X[f'{c}_{v}'] = (X[c] == v).astype(float).where(X[c].notna())
            X = X.drop(columns=c)
        sites[s] = (X.to_numpy(float), (d.num > 0).astype(int).to_numpy())
    pool = sites['cleveland']
    return 'heart', pool, {'hungarian': sites['hungarian']}, {'va': sites['va'], 'switzerland': sites['switzerland']}

def load_cancer():
    b = load_breast_cancer()
    X, y = b.data, (b.target == 0).astype(int)                  # 1 = malignant
    tex = X[:, list(b.feature_names).index('mean texture')]
    smo = X[:, list(b.feature_names).index('mean smoothness')]
    qt, qs = np.quantile(tex, .7), np.quantile(smo, .7)
    idm = (tex <= qt) & (smo <= qs)
    sel = tex > qt
    tst = (tex <= qt) & (smo > qs)
    return 'cancer', (X[idm], y[idm]), {'high_texture': (X[sel], y[sel])}, {'high_smoothness': (X[tst], y[tst])}

# ---------------------------------------------------------------- models
def zoo(n_feat, seed):
    rng = np.random.default_rng(1000)                            # fixed subsets across repeats
    m = []
    for C in [1e-3, 1e-2, 1e-1, 1, 10, 100]: m.append((f'lr_C{C}', LogisticRegression(C=C, max_iter=2000), None, 'full'))
    for k in [1, 3, 7, 15, 31]: m.append((f'knn{k}', KNeighborsClassifier(k), None, 'full'))
    for dpt in [1, 2, 3, 4, 6, None]: m.append((f'dt{dpt}', DecisionTreeClassifier(max_depth=dpt, random_state=seed), None, 'full'))
    for dpt in [2, 4, None]: m.append((f'rf{dpt}', RandomForestClassifier(100, max_depth=dpt, random_state=seed), None, 'full'))
    for dpt in [1, 2, 3]: m.append((f'gb{dpt}', GradientBoostingClassifier(max_depth=dpt, random_state=seed), None, 'full'))
    for g in ['scale', 0.01, 0.1, 1.0]: m.append((f'svm_g{g}', SVC(gamma=g), None, 'full'))
    m.append(('gnb', GaussianNB(), None, 'full'))
    for h in [(16,), (64,)]: m.append((f'mlp{h[0]}', MLPClassifier(h, alpha=1e-3, max_iter=1000, random_state=seed), None, 'full'))
    for f in rng.choice(n_feat, size=min(8, n_feat), replace=False):
        m.append((f'lr_f{f}', LogisticRegression(max_iter=2000), [int(f)], 'shortcut'))
    for i in range(6):
        m.append((f'lr_sub{i}', LogisticRegression(max_iter=2000), sorted(rng.choice(n_feat, 3, replace=False).tolist()), 'shortcut'))
    for i in range(4):
        m.append((f'dt_sub{i}', DecisionTreeClassifier(max_depth=3, random_state=seed), sorted(rng.choice(n_feat, 3, replace=False).tolist()), 'shortcut'))
    return m

# ---------------------------------------------------------------- metrics
def sw_weights(X, mult):
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    med = np.median(np.sqrt(D2[np.triu_indices(len(X), 1)]))
    sig = mult * med
    return 1.0 / np.exp(-D2 / (2 * sig * sig)).sum(1)

def balanced(yt, yp):
    return np.mean([np.mean(yp[yt == c] == c) for c in np.unique(yt)])

def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    Z = np.c_[np.ones_like(rz), rz]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    if ex.std() == 0 or ey.std() == 0: return np.nan
    return float(np.corrcoef(ex, ey)[0, 1])

def sp(a, b):
    r = spearmanr(a, b).correlation
    return float(r) if np.isfinite(r) else np.nan

def boot_ci(v, B=5000, seed=0):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    means = rng.choice(v, (B, len(v))).mean(1)
    return float(v.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975)), float((v > 0).mean())

# ---------------------------------------------------------------- run
def run(loader):
    name, (Xp, yp), sel, tst = loader()
    oods = {**{k: ('select', v) for k, v in sel.items()}, **{k: ('test', v) for k, v in tst.items()}}
    rows, scored = [], []
    for r in range(R):
        Xtr, Xid, ytr, yid = train_test_split(Xp, yp, test_size=.4, stratify=yp, random_state=r)
        imp = SimpleImputer(strategy='median').fit(Xtr); sc = StandardScaler().fit(imp.transform(Xtr))
        T = lambda X: sc.transform(imp.transform(X))
        Ztr, Zid = T(Xtr), T(Xid)
        Zo = {k: T(v[1][0]) for k, v in oods.items()}
        W = np.stack([sw_weights(Zid, m) for m in MULTS])                     # (n_mult, n_id)
        for mname, est, feats, kind in zoo(Ztr.shape[1], r):
            f = (lambda Z: Z) if feats is None else (lambda Z, fs=feats: Z[:, fs])
            est.fit(f(Ztr), ytr)
            c = (est.predict(f(Zid)) == yid).astype(float)
            rec = dict(dataset=name, rep=r, model=mname, kind=kind, id_acc=c.mean(),
                       id_bal=balanced(yid, est.predict(f(Zid))))
            for j, m in enumerate(MULTS): rec[f'sw_{j}'] = float((W[j] * c).sum() / W[j].sum())
            for k, (_, (Xo, yo)) in oods.items(): rec[f'ood_{k}'] = float((est.predict(f(Zo[k])) == yo).mean())
            rows.append(rec)
        neff = [(w.sum() ** 2 / (w ** 2).sum()) for w in W]
        scored.append(dict(rep=r, n_id=len(yid), neff=neff))
    df = pd.DataFrame(rows)

    # per repeat, per OOD set
    per = []
    for r, g in df.groupby('rep'):
        for k, (role, _) in oods.items():
            o = g[f'ood_{k}'].to_numpy()
            rec = dict(dataset=name, rep=r, ood=k, role=role, rho_acc=sp(g.id_acc, o), rho_bal=sp(g.id_bal, o),
                       prho_bal=partial_spearman(g.id_bal, o, g.id_acc))
            for j in range(len(MULTS)):
                rec[f'drho_{j}'] = sp(g[f'sw_{j}'], o) - rec['rho_acc']
                rec[f'prho_{j}'] = partial_spearman(g[f'sw_{j}'], o, g.id_acc)
            per.append(rec)
    per = pd.DataFrame(per)

    # tau selection on the selection set only
    s = per[per.role == 'select']
    jstar = int(np.nanargmax([s[f'drho_{j}'].mean() for j in range(len(MULTS))]))
    out = dict(dataset=name, n_pool=int(len(yp)), n_id_test=scored[0]['n_id'], n_models=int(df.model.nunique()),
               ood_sizes={k: int(len(v[1][1])) for k, v in oods.items()},
               ood_pos_rate={k: float(v[1][1].mean()) for k, v in oods.items()},
               m_star=float(MULTS[jstar]), neff_at_m_star=float(np.mean([x['neff'][jstar] for x in scored])),
               results={})
    for k, (role, _) in oods.items():
        q = per[per.ood == k]
        res = dict(role=role, rho_acc=boot_ci(q.rho_acc), rho_bal=boot_ci(q.rho_bal), prho_bal=boot_ci(q.prho_bal),
                   rho_sw_minus_acc=boot_ci(q[f'drho_{jstar}']), prho_sw=boot_ci(q[f'prho_{jstar}']))
        res['H1_supported'] = bool(role == 'test' and res['prho_sw'][1] > 0)
        out['results'][k] = res
    # H3 analogue: mean rank (1 = best) of shortcut-like models under plain acc vs SW-acc at m*
    rk = []
    for r, g in df.groupby('rep'):
        ra = rankdata(-g.id_acc); rs = rankdata(-g[f'sw_{jstar}'])
        sh = (g.kind == 'shortcut').to_numpy()
        rk.append((ra[sh].mean(), rs[sh].mean()))
    out['shortcut_mean_rank_acc_vs_sw'] = [float(np.mean([a for a, _ in rk])), float(np.mean([b for _, b in rk]))]
    curves = pd.DataFrame([dict(dataset=name, ood=k, mult=float(m),
                                drho=per[per.ood == k][f'drho_{j}'].mean(),
                                prho=per[per.ood == k][f'prho_{j}'].mean())
                           for k in oods for j, m in enumerate(MULTS)])
    return out, curves, per, df

if __name__ == '__main__':
    summ, curves, pers = [], [], []
    for L in [load_heart, load_cancer]:
        o, c, p, _ = run(L); summ.append(o); curves.append(c); pers.append(p)
        print(json.dumps(o, indent=1))
    json.dump(summ, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    curves = pd.concat(curves); curves.to_csv(os.path.join(OUT, 'curves.csv'), index=False)
    pd.concat(pers).to_csv(os.path.join(OUT, 'per_repeat.csv'), index=False)
