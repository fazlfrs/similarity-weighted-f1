"""E3d — confirm class-aware SW (width 0.4) on data it was not chosen on. Protocol: knowledgebase.md section 2.15.
Usage: python3 e3d_confirm.py e1 | pilots | summary      (writes results/e3d/)"""
import json, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import sw_metrics as M
import e1_synthetic as E

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'pilot_tabular'))
OUT = os.path.join(HERE, 'results', 'e3d'); os.makedirs(OUT, exist_ok=True)
LABELS = ['SW 0.4', 'class-aware SW 0.4', 'balanced', 'SW 1.0', 'class-aware SW 1.0', 'combined 0.4']


def score_vectors(Z, y, P):
    S4, S10 = M.gaussian_sim(Z, 0.4), M.gaussian_sim(Z, 1.0)
    W = {'SW 0.4': M.weights_from_sim(S4), 'SW 1.0': M.weights_from_sim(S10),
         'class-aware SW 0.4': M.class_aware_weights(S4, y), 'class-aware SW 1.0': M.class_aware_weights(S10, y),
         'combined 0.4': M.combined_weights(S4, y, 0.5)}
    out = {k: np.array([M.scores(y, p, w)['acc'] for p in P]) for k, w in W.items()}
    out['balanced'] = np.array([M.balanced_acc(y, p) for p in P]); out['acc'] = (P == y).mean(1)
    return out


def run_e1():
    rows = []
    for d in E.CFG:
        for seed in range(20):
            w_ = E.World(seed, d); models, T = E.fit_zoo(w_, seed)
            Xid, yid, _, _ = w_.sample(E.N_ID)
            P = np.array([f(Xid) for _, f in models]); sc = score_vectors(T(Xid), yid, P)
            for s in E.SHIFTS:
                Xo, yo, _, _ = w_.shifted(s, E.N_OOD)
                ood = np.array([np.mean(f(Xo) == yo) for _, f in models])
                rows.append(dict(source=f'E1 d{d}', set=s, seed=seed, **{l: M.partial_spearman(sc[l], ood, sc['acc']) for l in LABELS}))
            print(f'E1 d{d} seed {seed}', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'e3d_e1_per_seed.csv'), index=False)


def run_pilots():
    import pilot as PL
    rows = []
    for loader in [PL.load_cancer, PL.load_heart]:
        name, (Xp, yp), sel, tst = loader(); oods = {**sel, **tst}
        for r in range(PL.R):
            Xtr, Xid, ytr, yid = train_test_split(Xp, yp, test_size=.4, stratify=yp, random_state=r)
            imp = SimpleImputer(strategy='median').fit(Xtr); sc_ = StandardScaler().fit(imp.transform(Xtr))
            T = lambda X: sc_.transform(imp.transform(X))
            Ztr, Zid = T(Xtr), T(Xid); preds, oodp = [], {k: [] for k in oods}
            for mname, est, feats, kind in PL.zoo(Ztr.shape[1], r):
                f = (lambda Z: Z) if feats is None else (lambda Z, fs=feats: Z[:, fs])
                est.fit(f(Ztr), ytr); preds.append(est.predict(f(Zid)))
                for k, (Xo, yo) in oods.items(): oodp[k].append(float((est.predict(f(T(Xo))) == yo).mean()))
            P = np.array(preds); sc = score_vectors(Zid, yid, P)
            for k in oods:
                rows.append(dict(source=f'pilot {name}', set=k, seed=r, **{l: M.partial_spearman(sc[l], np.array(oodp[k]), sc['acc']) for l in LABELS}))
            print(f'{name} repeat {r}', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'e3d_pilots_per_seed.csv'), index=False)


def summary():
    e1 = pd.read_csv(os.path.join(OUT, 'e3d_e1_per_seed.csv')); pi = pd.read_csv(os.path.join(OUT, 'e3d_pilots_per_seed.csv'))
    base = e1[e1.set == 'none'].set_index(['source', 'seed'])[LABELS]
    g = e1[e1.set != 'none'].copy()
    for l in LABELS: g[l] = g[l].to_numpy() - base.loc[list(zip(g.source, g.seed)), l].to_numpy()
    table = {}
    for (src, s), q in pd.concat([g, pi]).groupby(['source', 'set']):
        table[f'{src} · {s}'] = {l: M.boot_ci(q[l]) for l in LABELS}
    means = pd.DataFrame({k: {l: v[l][0] for l in LABELS} for k, v in table.items()}).T
    agg = {l: dict(mean=float(means[l].mean()), worst=float(means[l].min()), best=float(means[l].max())) for l in LABELS}
    pil = means[[k.startswith('pilot') for k in means.index]]
    agg_p = {l: dict(mean=float(pil[l].mean()), worst=float(pil[l].min())) for l in LABELS}
    json.dump(dict(per_set=table, all_15=agg, pilots_5=agg_p), open(os.path.join(OUT, 'e3d_summary.json'), 'w'), indent=1)
    pd.set_option('display.width', 200); print(means.round(2)); print(pd.DataFrame(agg).round(3)); print('pilots', pd.DataFrame(agg_p).round(3))
    f = lambda v: f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
    for k, v in table.items(): print(k, ' | '.join(f'{l}: {f(v[l])}' for l in ['SW 0.4', 'class-aware SW 0.4', 'balanced']))


if __name__ == '__main__':
    {'e1': run_e1, 'pilots': run_pilots, 'summary': summary}[sys.argv[1]]()
