"""E1 — synthetic worlds: where does SW help, and does it resist near-copies? Protocol: knowledgebase.md section 2.10.

Each class is a mixture of K=4 Gaussian "kinds". In the familiar (ID) data one kind per class is common.
Shifted test sets: none (null), cov50 / cov100 (kind proportions move half-way / fully to reversed),
label20 / label80 (share of class 1 = 20% / 80%), concept (labels of one class-1 kind flip to class 0).
Usage: python3 e1_synthetic.py OUTDIR [--calibrate] [--seeds 20]
"""
import argparse, json, os, warnings, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
import sw_metrics as M

warnings.filterwarnings('ignore')
K = 4
PI_ID = np.array([.70, .15, .10, .05])
N_TRAIN, N_ID, N_OOD = 2000, 1000, 2000
M_PRIMARY = 1.0                                   # pre-registered width: sigma = 1 x median distance
MULTS = np.geomspace(0.03, 30, 25)                # descriptive curve only
CFG = {2: dict(spread=4.0, std=1.0), 8: dict(spread=1.6, std=1.0)}   # set by calibration (ID accuracy only)
SHIFTS = ['none', 'cov50', 'cov100', 'label20', 'label80', 'concept']


# ---------------------------------------------------------------- world
class World:
    def __init__(self, seed, d):
        self.rng = np.random.default_rng(seed); c = CFG[d]
        self.d, self.std = d, c['std']
        self.centers = {cl: self.rng.uniform(-c['spread'], c['spread'], (K, d)) for cl in (0, 1)}
        self.order = {cl: self.rng.permutation(K) for cl in (0, 1)}          # which kind is common
        self.pi = {cl: PI_ID[np.argsort(self.order[cl])] for cl in (0, 1)}

    def sample(self, n, prior=.5, pi=None, flip_kind=None):
        pi = pi or self.pi
        y = (self.rng.random(n) < prior).astype(int)
        kind = np.array([self.rng.choice(K, p=pi[c]) for c in y])
        X = np.array([self.centers[c][k] for c, k in zip(y, kind)]) + self.rng.normal(0, self.std, (n, self.d))
        lab = y.copy()
        if flip_kind is not None:
            lab[(y == 1) & (kind == flip_kind)] = 0
        return X, lab, y, kind

    def shifted(self, name, n):
        rev = {c: PI_ID[::-1][np.argsort(self.order[c])] for c in (0, 1)}       # common kind becomes rarest
        if name == 'none':    return self.sample(n)
        if name == 'cov50':   return self.sample(n, pi={c: .5 * self.pi[c] + .5 * rev[c] for c in (0, 1)})
        if name == 'cov100':  return self.sample(n, pi=rev)
        if name == 'label20': return self.sample(n, prior=.2)
        if name == 'label80': return self.sample(n, prior=.8)
        if name == 'concept': return self.sample(n, flip_kind=int(self.order[1][1]))   # second-most-common class-1 kind
        raise ValueError(name)


# ---------------------------------------------------------------- models
def zoo(d, seed):
    m = []
    for C in [.01, 1, 100]: m.append((f'lr_C{C}', LogisticRegression(C=C, max_iter=2000), None, None))
    for k in [1, 5, 15, 51]: m.append((f'knn{k}', KNeighborsClassifier(k), None, None))
    for dp in [1, 2, 3, 5, None]: m.append((f'dt{dp}', DecisionTreeClassifier(max_depth=dp, random_state=seed), None, None))
    for dp in [2, 4, None]: m.append((f'rf{dp}', RandomForestClassifier(100, max_depth=dp, random_state=seed), None, None))
    for dp in [1, 2, 3]: m.append((f'gb{dp}', GradientBoostingClassifier(max_depth=dp, random_state=seed), None, None))
    for g in ['scale', .1, 1.0, 10.0]: m.append((f'svm_g{g}', SVC(gamma=g), None, None))
    m += [('gnb', GaussianNB(), None, None), ('lda', LinearDiscriminantAnalysis(), None, None), ('qda', QuadraticDiscriminantAnalysis(reg_param=.1), None, None)]
    for h in [8, 64]: m.append((f'mlp{h}', MLPClassifier((h,), alpha=1e-3, max_iter=800, random_state=seed), None, None))
    for f in range(min(d, 4)): m.append((f'lr_feat{f}', LogisticRegression(max_iter=2000), [f], None))
    for name, est in [('lr', LogisticRegression(max_iter=2000)), ('rf', RandomForestClassifier(100, random_state=seed)), ('svm', SVC())]:
        m.append((f'{name}_n200', est, None, 200))                          # trained on 200 points only
    return m


def fit_zoo(world, seed):
    Xtr, ytr, _, _ = world.sample(N_TRAIN)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    T = lambda X: (X - mu) / sd
    fitted = []
    rng = np.random.default_rng(seed + 999)
    for name, est, feats, nsub in zoo(world.d, seed):
        idx = rng.choice(N_TRAIN, nsub, replace=False) if nsub else slice(None)
        f = (lambda Z: Z) if feats is None else (lambda Z, fs=feats: Z[:, fs])
        est.fit(f(T(Xtr)[idx]), ytr[idx])
        fitted.append((name, lambda X, e=est, f=f: e.predict(f(T(X)))))
    return fitted, T


# ---------------------------------------------------------------- one seed
def run_seed(seed, d, calibrate=False):
    w_ = World(seed, d)
    models, T = fit_zoo(w_, seed)
    Xid, yid, _, kid = w_.sample(N_ID)
    pid = {n: f(Xid) for n, f in models}
    acc_id = np.array([np.mean(pid[n] == yid) for n, _ in models])
    if calibrate:
        return dict(seed=seed, d=d, id_acc_min=float(acc_id.min()), id_acc_med=float(np.median(acc_id)), id_acc_max=float(acc_id.max()))

    Zid = T(Xid)
    W = {float(m): M.sw_weights(Zid, m) for m in MULTS}
    w1 = M.sw_weights(Zid, M_PRIMARY)
    rng = np.random.default_rng(seed + 7)
    wperm = [rng.permutation(w1) for _ in range(10)]
    names = [n for n, _ in models]
    sc = {n: M.scores(yid, pid[n], w1) for n in names}
    tr = {n: M.scores(yid, pid[n]) for n in names}
    sw_acc = np.array([sc[n]['acc'] for n in names]); sw_f1 = np.array([sc[n]['f1'] for n in names])
    f1_id = np.array([tr[n]['f1'] for n in names])
    bal = np.array([M.balanced_acc(yid, pid[n]) for n in names])
    perm = [np.array([M.scores(yid, pid[n], wp)['acc'] for n in names]) for wp in wperm]
    curve = {m: np.array([M.scores(yid, pid[n], W[m])['acc'] for n in names]) for m in W}

    recs = []
    for s in SHIFTS:
        Xo, yo, _, _ = w_.shifted(s, N_OOD)
        ood = np.array([np.mean(f(Xo) == yo) for _, f in models])
        ood_f1 = np.array([M.scores(yo, f(Xo))['f1'] for _, f in models])
        rr, ww = M.who_was_right(sw_acc, acc_id, ood)
        r = dict(seed=seed, d=d, shift=s, n_eff=M.n_eff(w1),
                 rho_acc=float(pd.Series(acc_id).corr(pd.Series(ood), method='spearman')),
                 prho_sw=M.partial_spearman(sw_acc, ood, acc_id),
                 prho_bal=M.partial_spearman(bal, ood, acc_id),
                 prho_perm=float(np.nanmean([M.partial_spearman(p, ood, acc_id) for p in perm])),
                 prho_swf1=M.partial_spearman(sw_f1, ood_f1, f1_id),
                 right=rr, wrong=ww,
                 regret_acc=M.regret(acc_id, ood), regret_sw=M.regret(sw_acc, ood), regret_bal=M.regret(bal, ood))
        for j, m in enumerate(W): r[f'curve_{j}'] = M.partial_spearman(curve[m], ood, acc_id)
        recs.append(r)

    # ---- redundancy (RQ1): near-copies of one kind added to the ID test
    red = []
    for which, k in [('common', int(w_.order[1][0])), ('rare', int(w_.order[1][-1]))]:
        idx = np.where((yid == 1) & (kid == k))[0]
        for c in [1, 3]:
            rep = np.repeat(idx, c)
            Xd = np.vstack([Xid, Xid[rep] + rng.normal(0, .02 * w_.std, (len(rep), d))])
            yd = np.r_[yid, yid[rep]]
            wd = M.sw_weights(T(Xd), M_PRIMARY)
            acc_d = np.array([np.mean(np.r_[pid[n], pid[n][rep]] == yd) for n in names])
            sw_d = np.array([M.scores(yd, np.r_[pid[n], pid[n][rep]], wd)['acc'] for n in names])
            red.append(dict(seed=seed, d=d, kind=which, copies=c, added=int(len(rep)),
                            tau_acc=M.kendall(acc_id, acc_d), tau_sw=M.kendall(sw_acc, sw_d),
                            change_acc=float(np.mean(np.abs(acc_d - acc_id))), change_sw=float(np.mean(np.abs(sw_d - sw_acc)))))
    return recs, red


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--calibrate', action='store_true'); ap.add_argument('--seeds', type=int, default=20)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.calibrate:
        rows = [run_seed(s, d, True) for d in CFG for s in range(3)]
        print(pd.DataFrame(rows).to_string(index=False)); return
    t0 = time.time(); per, red = [], []
    for d in CFG:
        for s in range(a.seeds):
            r, rd = run_seed(s, d); per += r; red += rd
            print(f'd={d} seed={s} done ({time.time() - t0:.0f}s)', flush=True)
    per, red = pd.DataFrame(per), pd.DataFrame(red)
    per.to_csv(os.path.join(a.out, 'e1_per_seed.csv'), index=False); red.to_csv(os.path.join(a.out, 'e1_redundancy_per_seed.csv'), index=False)
    summ = {}
    for d in CFG:
        for s in SHIFTS:
            q = per[(per.d == d) & (per['shift'] == s)]
            summ[f'd{d}_{s}'] = dict(
                rho_acc=M.boot_ci(q.rho_acc), prho_sw=M.boot_ci(q.prho_sw), prho_bal=M.boot_ci(q.prho_bal),
                prho_perm=M.boot_ci(q.prho_perm), prho_swf1=M.boot_ci(q.prho_swf1),
                sw_right_share=float(q.right.sum() / max(1, q.right.sum() + q.wrong.sum())),
                regret_acc=M.boot_ci(q.regret_acc), regret_sw=M.boot_ci(q.regret_sw), regret_bal=M.boot_ci(q.regret_bal),
                curve=[float(q[f'curve_{j}'].mean()) for j in range(len(MULTS))], n_eff=float(q.n_eff.mean()))
        for (kind, c), q in red[red.d == d].groupby(['kind', 'copies']):
            summ[f'd{d}_red_{kind}_x{c}'] = dict(tau_acc=M.boot_ci(q.tau_acc), tau_sw=M.boot_ci(q.tau_sw),
                                                 tau_diff=M.boot_ci(q.tau_sw - q.tau_acc),
                                                 change_acc=M.boot_ci(q.change_acc), change_sw=M.boot_ci(q.change_sw))
    summ['mults'] = [float(m) for m in MULTS]
    json.dump(summ, open(os.path.join(a.out, 'e1_summary.json'), 'w'), indent=1)
    print(f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
