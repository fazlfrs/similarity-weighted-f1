"""Exploratory follow-up to pilot.py (NOT part of the pre-registered protocol; run after seeing pilot results).

E1  permutation control: the m* weights shuffled across ID items (same weight distribution and N_eff, no link to density)
E2  partial Spearman of SW-acc given BOTH ID accuracy and ID balanced accuracy
E3  class-aware kernel k(i,j)*[y_i = y_j]: tends to balanced accuracy as tau grows and to accuracy as tau shrinks
Usage: python3 explore.py   -> results/explore.json
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import pilot as P

M_STAR = 0.9486832980505137          # selected by pilot.py on the selection sets (same value for both datasets)
NPERM = 20

def partial_multi(x, y, Zs):
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([np.ones(len(rx))] + [rankdata(z) for z in Zs])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    if ex.std() == 0 or ey.std() == 0: return np.nan
    return float(np.corrcoef(ex, ey)[0, 1])

def class_weights(Z, y, mult):
    D2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    med = np.median(np.sqrt(D2[np.triu_indices(len(Z), 1)]))
    K = np.exp(-D2 / (2 * (mult * med) ** 2)) * (y[:, None] == y[None, :])
    return 1.0 / K.sum(1)

def run(loader):
    name, (Xp, yp), sel, tst = loader()
    oods = {**{k: ('select', v) for k, v in sel.items()}, **{k: ('test', v) for k, v in tst.items()}}
    recs = []
    for r in range(P.R):
        Xtr, Xid, ytr, yid = train_test_split(Xp, yp, test_size=.4, stratify=yp, random_state=r)
        imp = SimpleImputer(strategy='median').fit(Xtr); sc = StandardScaler().fit(imp.transform(Xtr))
        T = lambda X: sc.transform(imp.transform(X))
        Ztr, Zid = T(Xtr), T(Xid); Zo = {k: T(v[1][0]) for k, v in oods.items()}
        w = P.sw_weights(Zid, M_STAR)
        rng = np.random.default_rng(r)
        wperm = [rng.permutation(w) for _ in range(NPERM)]
        wc = {m: class_weights(Zid, yid, m) for m in P.MULTS}
        rows = []
        for mname, est, feats, kind in P.zoo(Ztr.shape[1], r):
            f = (lambda Z: Z) if feats is None else (lambda Z, fs=feats: Z[:, fs])
            est.fit(f(Ztr), ytr); pr = est.predict(f(Zid)); c = (pr == yid).astype(float)
            row = dict(acc=c.mean(), bal=P.balanced(yid, pr), sw=(w * c).sum() / w.sum())
            for i, wp in enumerate(wperm): row[f'perm{i}'] = (wp * c).sum() / wp.sum()
            for j, m in enumerate(P.MULTS): row[f'cls{j}'] = (wc[m] * c).sum() / wc[m].sum()
            for k, (_, (Xo, yo)) in oods.items(): row[f'ood_{k}'] = float((est.predict(f(Zo[k])) == yo).mean())
            rows.append(row)
        g = pd.DataFrame(rows)
        for k, (role, _) in oods.items():
            o = g[f'ood_{k}']
            rec = dict(rep=r, ood=k, role=role,
                       prho_sw=P.partial_spearman(g.sw, o, g.acc),
                       prho_perm=float(np.nanmean([P.partial_spearman(g[f'perm{i}'], o, g.acc) for i in range(NPERM)])),
                       prho_sw_given_acc_bal=partial_multi(g.sw, o, [g.acc, g.bal]),
                       prho_bal=P.partial_spearman(g.bal, o, g.acc))
            for j in range(len(P.MULTS)): rec[f'prho_cls{j}'] = P.partial_spearman(g[f'cls{j}'], o, g.acc)
            recs.append(rec)
    per = pd.DataFrame(recs)
    out = {}
    for k, (role, _) in oods.items():
        q = per[per.ood == k]
        cls_curve = [float(q[f'prho_cls{j}'].mean()) for j in range(len(P.MULTS))]
        out[k] = dict(role=role, prho_sw=P.boot_ci(q.prho_sw), prho_perm_control=P.boot_ci(q.prho_perm),
                      prho_sw_given_acc_and_bal=P.boot_ci(q.prho_sw_given_acc_bal), prho_bal=P.boot_ci(q.prho_bal),
                      class_kernel_prho_by_mult=dict(zip([round(float(m), 3) for m in P.MULTS], [round(v, 3) for v in cls_curve])))
    return name, out, per

if __name__ == '__main__':
    res = {}
    for L in [P.load_heart, P.load_cancer]:
        name, out, _ = run(L); res[name] = out
    json.dump(res, open(os.path.join(P.OUT, 'explore.json'), 'w'), indent=1)
    f = lambda v: f'{v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]'
    for d, o in res.items():
        for k, r in o.items():
            print(d, k, r['role'])
            print('   SW|acc', f(r['prho_sw']), ' permuted-weights|acc', f(r['prho_perm_control']),
                  ' SW|acc,bal', f(r['prho_sw_given_acc_and_bal']), ' bal|acc', f(r['prho_bal']))
            c = r['class_kernel_prho_by_mult']; ks = list(c)
            print('   class-kernel prho at m=', {m: c[m] for m in ks[::3]})
