"""IC: Iris with cosine similarity inside SW-F1 (protocol: knowledgebase.md 2.30, fixed before running; exploratory).
python3 ic_iris_cosine.py -> results/ic_iris"""
import json, os, warnings
import numpy as np, pandas as pd
from sklearn.datasets import load_iris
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
SEEDS, OUT, TARGET = 20, 'results/ic_iris', 'LR sepal only'


def models(seed):
    return [('LR', LogisticRegression(max_iter=2000), None), ('LR C=0.01', LogisticRegression(C=.01, max_iter=2000), None),
            ('kNN 1', KNeighborsClassifier(1), None), ('kNN 5', KNeighborsClassifier(5), None), ('kNN 25', KNeighborsClassifier(25), None),
            ('tree d1', DecisionTreeClassifier(max_depth=1, random_state=seed), None), ('tree d3', DecisionTreeClassifier(max_depth=3, random_state=seed), None),
            ('tree full', DecisionTreeClassifier(random_state=seed), None), ('random forest', RandomForestClassifier(200, random_state=seed), None),
            ('grad. boosting', GradientBoostingClassifier(random_state=seed), None), ('SVM linear', SVC(kernel='linear'), None),
            ('SVM RBF', SVC(), None), ('Gaussian NB', GaussianNB(), None), ('LDA', LinearDiscriminantAnalysis(), None),
            ('QDA', QuadraticDiscriminantAnalysis(), None), ('MLP', MLPClassifier((32,), max_iter=3000, random_state=seed), None),
            ('LR sepal width only', LogisticRegression(max_iter=2000), [1]), (TARGET, LogisticRegression(max_iter=2000), [0, 1])]


def cos(A):
    U = A / np.linalg.norm(A, axis=1, keepdims=True); return np.clip(U @ U.T, -1, 1)


def sims(Xraw, Z):
    C = cos(Z); d = np.sqrt(np.maximum(2 * (1 - C), 0)); med = np.median(d[np.triu_indices(len(Z), 1)]); s = .2 * med
    return {'cosine raw': np.maximum(cos(Xraw), 0), 'cosine std clipped': np.maximum(C, 0),
            'cosine kernel 0.2': np.exp(-(1 - C) / (s * s)), 'Euclid 0.02': M.gaussian_sim(Z, .02)}


def macro_f1(y, p, w):
    f = []
    for c in np.unique(y):
        tp = w[(y == c) & (p == c)].sum(); fp = w[(y != c) & (p == c)].sum(); fn = w[(y == c) & (p != c)].sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0)
    return float(np.mean(f))


def ranks(v):                                        # 1 = best, ties share the average place
    return pd.Series(v).rank(ascending=False, method='average').to_numpy()


def run(X, y, seed):
    tr, te = train_test_split(np.arange(len(y)), test_size=.5, stratify=y, random_state=seed)
    sc = StandardScaler().fit(X[tr]); Z = sc.transform(X)
    names, P = [], []
    for n, est, f in models(seed):
        cols = slice(None) if f is None else f
        est.fit(Z[tr][:, cols], y[tr]); names.append(n); P.append(est.predict(Z[te][:, cols]))
    P, yt = np.array(P), y[te]
    S = sims(X[te], Z[te]); W = {k: M.weights_from_sim(s) for k, s in S.items()}
    rec = []
    for k, w in [('macro-F1', np.ones(len(yt)))] + list(W.items()):
        rec.append({'score': k, **{n: macro_f1(yt, p, w) for n, p in zip(names, P)}})
    acc = {n: float((p == yt).mean()) for n, p in zip(names, P)}
    clean = pd.DataFrame(rec).set_index('score')
    out = dict(seed=seed, n_test=len(yt))
    for k in W:
        out[f'tau|{k}'] = M.kendall(clean.loc['macro-F1'].to_numpy(), clean.loc[k].to_numpy())
        out[f'neff|{k}'] = M.n_eff(W[k]) / len(yt)
        for c in range(3):
            out[f'share{c}|{k}'] = float(W[k][yt == c].sum() / W[k].sum())
    # copy test: 3 copies of each test item the target gets right, within a random 30% of the test
    ti = names.index(TARGET); rng = np.random.default_rng(1000 + seed)
    pick = rng.choice(len(yt), int(round(.3 * len(yt))), replace=False); pick = pick[P[ti, pick] == yt[pick]]
    idx = np.concatenate([np.arange(len(yt))] + [pick] * 3)
    Xp, Zp, yp, Pp = X[te][idx], Z[te][idx], yt[idx], P[:, idx]
    Sp = sims(Xp, Zp)
    for k, w0 in [('macro-F1', None)] + [(k, None) for k in Sp]:
        wc = np.ones(len(yt)) if k == 'macro-F1' else W[k]; wp = np.ones(len(yp)) if k == 'macro-F1' else M.weights_from_sim(Sp[k])
        rc = ranks([macro_f1(yt, p, wc) for p in P])[ti]; rp = ranks([macro_f1(yp, p, wp) for p in Pp])[ti]
        out[f'climb|{k}'] = float(rc - rp)
    return out, clean, acc


def main():
    os.makedirs(OUT, exist_ok=True); X, y = load_iris(return_X_y=True)
    rows, cl, ac = [], [], []
    for s in range(SEEDS):
        o, c, a = run(X, y, s); rows.append(o); cl.append(c); ac.append(a)
    df = pd.DataFrame(rows); df.to_csv(f'{OUT}/ic_per_seed.csv', index=False)
    mean = sum(cl) / len(cl); mean.loc['accuracy'] = pd.Series({k: np.mean([a[k] for a in ac]) for k in ac[0]})
    mean.T.to_csv(f'{OUT}/ic_model_scores.csv')
    ks = list(sims(X[:5], X[:5]).keys())
    S = {k: {'tau_clean': M.boot_ci(df[f'tau|{k}']), 'neff': float(df[f'neff|{k}'].mean()),
             'class_shares': [float(df[f'share{c}|{k}'].mean()) for c in range(3)],
             'climb': M.boot_ci(df[f'climb|{k}']), 'cut': M.boot_ci(df['climb|macro-F1'] - df[f'climb|{k}'])} for k in ks}
    S['climb_macroF1'] = M.boot_ci(df['climb|macro-F1'])
    json.dump(S, open(f'{OUT}/ic_summary.json', 'w'), indent=1)
    pd.set_option('display.width', 200)
    print((mean.T * 100).round(1).sort_values('macro-F1', ascending=False).to_string())
    f = lambda v: f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
    print(f"\ntarget '{TARGET}' climbs under macro-F1: {f(S['climb_macroF1'])}")
    for k in ks:
        e = S[k]; print(f"{k:20s} tau {f(e['tau_clean'])}  Neff/n {e['neff']:.2f}  shares {[round(x, 2) for x in e['class_shares']]}  climb {f(e['climb'])}  cut {f(e['cut'])}")


if __name__ == '__main__':
    main()
