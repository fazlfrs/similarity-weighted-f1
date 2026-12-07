"""IC2: Wine and Digits (and Iris, rerun) with cosine similarity inside SW-F1 (protocol: knowledgebase.md 2.31, fixed before running; exploratory).
python3 ic2_cosine.py [iris|wine|digits ...] -> results/ic2_cosine"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.datasets import load_iris, load_wine, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
import sw_metrics as M

warnings.filterwarnings('ignore')
SEEDS, OUT = 20, 'results/ic2_cosine'
LOAD = {'iris': load_iris, 'wine': load_wine, 'digits': load_digits}
SIMS = ['cosine raw', 'cosine std clipped', 'cosine kernel std 0.2', 'cosine kernel raw 0.2', 'Euclid 0.02']


def models(seed, top):
    return [('LR', LogisticRegression(max_iter=3000), None), ('LR C=0.01', LogisticRegression(C=.01, max_iter=3000), None),
            ('kNN 1', KNeighborsClassifier(1), None), ('kNN 5', KNeighborsClassifier(5), None), ('kNN 25', KNeighborsClassifier(25), None),
            ('tree d1', DecisionTreeClassifier(max_depth=1, random_state=seed), None), ('tree d3', DecisionTreeClassifier(max_depth=3, random_state=seed), None),
            ('tree full', DecisionTreeClassifier(random_state=seed), None), ('random forest', RandomForestClassifier(200, random_state=seed), None),
            ('grad. boosting', GradientBoostingClassifier(n_estimators=100, random_state=seed), None), ('SVM linear', SVC(kernel='linear'), None),
            ('SVM RBF', SVC(), None), ('Gaussian NB', GaussianNB(), None), ('LDA', LinearDiscriminantAnalysis(), None),
            ('QDA', QuadraticDiscriminantAnalysis(reg_param=0.0), None), ('MLP', MLPClassifier((32,), max_iter=3000, random_state=seed), None),
            ('LR 1 feature', LogisticRegression(max_iter=3000), top[:1]), ('LR 2 features', LogisticRegression(max_iter=3000), top[:2])]


def cos(A):
    n = np.linalg.norm(A, axis=1, keepdims=True); U = A / np.where(n > 0, n, 1); return np.clip(U @ U.T, -1, 1)


def ckernel(C, mult=.2):
    d = np.sqrt(np.maximum(2 * (1 - C), 0)); s = mult * np.median(d[np.triu_indices(len(C), 1)])
    return np.exp(-(1 - C) / (s * s))


def sims(Xraw, Z):
    Cr, Cz = cos(Xraw), cos(Z)
    return {'cosine raw': np.maximum(Cr, 0), 'cosine std clipped': np.maximum(Cz, 0), 'cosine kernel std 0.2': ckernel(Cz),
            'cosine kernel raw 0.2': ckernel(Cr), 'Euclid 0.02': M.gaussian_sim(Z, .02)}


def macro_f1(y, p, w, classes):
    f = []
    for c in classes:
        tp = w[(y == c) & (p == c)].sum(); fp = w[(y != c) & (p == c)].sum(); fn = w[(y == c) & (p != c)].sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0)
    return float(np.mean(f))


def ranks(v):
    return pd.Series(v).rank(ascending=False, method='average').to_numpy()


def run(X, y, seed):
    tr, te = train_test_split(np.arange(len(y)), test_size=.5, stratify=y, random_state=seed)
    Z = StandardScaler().fit(X[tr]).transform(X); top = list(np.argsort(-X[tr].var(0)))
    classes = np.unique(y); names, P = [], []
    for n, est, f in models(seed, top):
        cols = slice(None) if f is None else f
        est.fit(Z[tr][:, cols], y[tr]); names.append(n); P.append(est.predict(Z[te][:, cols]))
    P, yt, Xt, Zt = np.array(P), y[te], X[te], Z[te]
    W = {k: M.weights_from_sim(s) for k, s in sims(Xt, Zt).items()}
    ones = np.ones(len(yt))
    clean = {'macro-F1': np.array([macro_f1(yt, p, ones, classes) for p in P])}
    clean.update({k: np.array([macro_f1(yt, p, w, classes) for p in P]) for k, w in W.items()})
    out = dict(seed=seed, n_test=len(yt))
    cnt = np.array([(yt == c).mean() for c in classes])
    for k, w in W.items():
        out[f'tau|{k}'] = M.kendall(clean['macro-F1'], clean[k]); out[f'neff|{k}'] = M.n_eff(w) / len(yt)
        ratio = np.array([w[yt == c].sum() / w.sum() for c in classes]) / cnt
        out[f'ratio_min|{k}'], out[f'ratio_max|{k}'] = float(ratio.min()), float(ratio.max())
    rng = np.random.default_rng(1000 + seed); sub = rng.choice(len(yt), int(round(.3 * len(yt))), replace=False)
    climbs = {k: [] for k in clean}
    for ti in range(len(P)):
        pick = sub[P[ti, sub] == yt[sub]]; idx = np.concatenate([np.arange(len(yt))] + [pick] * 3)
        yp, Pp = yt[idx], P[:, idx]; Wp = {k: M.weights_from_sim(s) for k, s in sims(Xt[idx], Zt[idx]).items()}
        for k in clean:
            wp = np.ones(len(yp)) if k == 'macro-F1' else Wp[k]
            climbs[k].append(ranks(clean[k])[ti] - ranks([macro_f1(yp, p, wp, classes) for p in Pp])[ti])
    for k, v in climbs.items():
        out[f'climb|{k}'] = float(np.mean(v))
    return out, clean, names, {n: float((p == yt).mean()) for n, p in zip(names, P)}


def main(dsets):
    os.makedirs(OUT, exist_ok=True); S = {}
    for ds in dsets:
        t0 = time.time(); X, y = LOAD[ds](return_X_y=True); X = X.astype(float)
        rows, cl, ac = [], [], []
        for s in range(SEEDS):
            o, c, names, a = run(X, y, s); rows.append(o); cl.append(c); ac.append(a)
        df = pd.DataFrame(rows); df.to_csv(f'{OUT}/{ds}_per_seed.csv', index=False)
        tab = pd.DataFrame({k: np.mean([c[k] for c in cl], 0) for k in cl[0]}, index=names)
        tab['accuracy'] = [np.mean([a[n] for a in ac]) for n in names]; tab.to_csv(f'{OUT}/{ds}_model_scores.csv')
        Xr = X[:300]; Cr = cos(Xr); iu = np.triu_indices(len(Xr), 1)
        e = {'n': len(y), 'd': X.shape[1], 'classes': int(len(np.unique(y))), 'raw_cos_min': float(Cr[iu].min()), 'raw_cos_median': float(np.median(Cr[iu])),
             'climb_macroF1': M.boot_ci(df['climb|macro-F1'])}
        for k in SIMS:
            e[k] = {'tau': M.boot_ci(df[f'tau|{k}']), 'neff': float(df[f'neff|{k}'].mean()), 'ratio_min': float(df[f'ratio_min|{k}'].mean()),
                    'ratio_max': float(df[f'ratio_max|{k}'].mean()), 'climb': M.boot_ci(df[f'climb|{k}']), 'cut': M.boot_ci(df['climb|macro-F1'] - df[f'climb|{k}'])}
        S[ds] = e; json.dump(S, open(f'{OUT}/ic2_summary.json', 'w'), indent=1)
        f = lambda v: f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
        print(f"\n=== {ds}: n {e['n']}, d {e['d']}, classes {e['classes']}, raw cos min {e['raw_cos_min']:.2f} median {e['raw_cos_median']:.2f} ({time.time() - t0:.0f}s)")
        print((tab * 100).round(1).sort_values('macro-F1', ascending=False).to_string())
        print(f"mean climb over targets, macro-F1: {f(e['climb_macroF1'])}")
        for k in SIMS:
            q = e[k]; print(f"{k:22s} tau {f(q['tau'])}  Neff/n {q['neff']:.2f}  class ratio {q['ratio_min']:.2f}-{q['ratio_max']:.2f}  climb {f(q['climb'])}  cut {f(q['cut'])}", flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or ['iris', 'wine', 'digits'])
