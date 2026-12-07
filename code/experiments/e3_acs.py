"""E3 (tabular) — natural shift across US states: ACSIncome 2018. Protocol: knowledgebase.md section 2.12.

Models learn from California; scored on a held-out CA test (ID); checked on a fresh CA sample (no-shift reference)
and on 11 other states. Similarity: Gower distance on the 10 ACSIncome features (numeric range-scaled, categorical match).
Usage: python3 e3_acs.py OUTDIR [--seeds 20]
"""
import argparse, json, os, time, warnings
import numpy as np, pandas as pd
from folktables import ACSDataSource, ACSIncome
import sw_metrics as M
import e1_synthetic as E

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE, TARGETS = 'CA', ['TX', 'NY', 'FL', 'IL', 'PA', 'OH', 'WA', 'GA', 'MS', 'SD', 'PR']
N_TRAIN, N_ID, N_OOD = 4000, 1000, 2000
NUM = ['AGEP', 'WKHP', 'SCHL']                       # SCHL is ordinal (education level)
CAT = ['COW', 'MAR', 'OCCP2', 'POBP2', 'RELP', 'SEX', 'RAC1P']


def load_state(st):
    src = ACSDataSource(survey_year='2018', horizon='1-Year', survey='person', root_dir=os.path.join(HERE, 'data', 'acs'))
    X, y, _ = ACSIncome.df_to_pandas(src.get_data(states=[st], download=False))
    X = X.copy()
    X['OCCP2'] = (X.OCCP // 1000).astype(int)        # 10 broad occupation groups
    X['POBP2'] = np.where(X.POBP < 100, 0, X.POBP // 100).astype(int)   # US-born vs world region of birth
    return X[NUM + CAT].reset_index(drop=True), y.iloc[:, 0].astype(int).to_numpy()


class Encoder:
    def __init__(self, X):
        self.lo, self.hi = X[NUM].min(), X[NUM].max()
        self.cats = {c: sorted(X[c].unique()) for c in CAT}
        self.mu = X[NUM].mean(); self.sd = X[NUM].std() + 1e-9
    def model(self, X):                               # standardised numeric + one-hot categorical
        parts = [((X[NUM] - self.mu) / self.sd).to_numpy()]
        for c in CAT: parts.append((X[c].to_numpy()[:, None] == np.array(self.cats[c])[None, :]).astype(float))
        return np.hstack(parts)
    def gower(self, X):                               # Gower distance matrix (mean over features)
        R = ((X[NUM] - self.lo) / (self.hi - self.lo)).clip(0, 1).to_numpy()
        D = np.abs(R[:, None, :] - R[None, :, :]).sum(-1)
        for c in CAT:
            v = X[c].to_numpy(); D += (v[:, None] != v[None, :])
        return D / (len(NUM) + len(CAT))


def sim_gauss(D, mult):
    med = np.median(D[np.triu_indices(len(D), 1)])
    return np.exp(-D ** 2 / (2 * (mult * med) ** 2))


def sim_knn(D, k=7):
    s = np.maximum(np.sort(D, 1)[:, k], 1e-6 * np.median(D))
    return np.exp(-D ** 2 / (2 * s[:, None] * s[None, :]))


WIDTHS = {'g0.4': lambda D: sim_gauss(D, .4), 'g1.0': lambda D: sim_gauss(D, 1.0), 'knn7': sim_knn}
SIMF = WIDTHS
DUMP = None


def run_seed(seed, data):
    rng = np.random.default_rng(seed)
    Xs, ys = data[SOURCE]
    idx = rng.permutation(len(ys)); tr, te, fr = idx[:N_TRAIN], idx[N_TRAIN:N_TRAIN + N_ID], idx[N_TRAIN + N_ID:N_TRAIN + N_ID + N_OOD]
    enc = Encoder(Xs.iloc[tr])
    Ztr, ytr = enc.model(Xs.iloc[tr]), ys[tr]
    Xid, yid = Xs.iloc[te], ys[te]; Zid = enc.model(Xid)
    tests = {'CA_fresh': (Xs.iloc[fr], ys[fr])}
    for st in TARGETS:
        Xt, yt = data[st]; j = rng.choice(len(yt), min(N_OOD, len(yt)), replace=False); tests[st] = (Xt.iloc[j], yt[j])
    preds_id, preds_t, names = [], {k: [] for k in tests}, []
    for name, est, feats, nsub in E.zoo(Ztr.shape[1], seed):
        if feats is not None:
            feats = [int(f) for f in rng.choice(len(NUM), 1)]  # single-feature models use one numeric feature
        sub = rng.choice(len(ytr), nsub, replace=False) if nsub else slice(None)
        f = (lambda Z: Z) if feats is None else (lambda Z, fs=feats: Z[:, fs])
        est.fit(f(Ztr)[sub], ytr[sub]); names.append(name)
        preds_id.append(est.predict(f(Zid)))
        for k, (Xt, yt) in tests.items(): preds_t[k].append(est.predict(f(enc.model(Xt))))
    P = np.array(preds_id)
    D = enc.gower(Xid)
    W = {w: M.weights_from_sim(fn(D)) for w, fn in WIDTHS.items()}
    acc = (P == yid).mean(1); f1 = np.array([M.scores(yid, p)['f1'] for p in P])
    bal = np.array([M.balanced_acc(yid, p) for p in P])
    sw = {w: np.array([M.scores(yid, p, W[w])['acc'] for p in P]) for w in W}
    swf1 = {w: np.array([M.scores(yid, p, W[w])['f1'] for p in P]) for w in W}
    wperm = [rng.permutation(W['g0.4']) for _ in range(10)]
    perm = [np.array([M.scores(yid, p, wp)['acc'] for p in P]) for wp in wperm]
    recs = []
    for k, (Xt, yt) in tests.items():
        Pt = np.array(preds_t[k]); ood = (Pt == yt).mean(1); oodf1 = np.array([M.scores(yt, p)['f1'] for p in Pt])
        r = dict(seed=seed, test=k, pos_rate=float(yt.mean()), rho_acc=float(pd.Series(acc).corr(pd.Series(ood), method='spearman')),
                 prho_bal=M.partial_spearman(bal, ood, acc),
                 prho_perm=float(np.nanmean([M.partial_spearman(p, ood, acc) for p in perm])),
                 regret_acc=M.regret(acc, ood))
        for w in W:
            r[f'prho_sw_{w}'] = M.partial_spearman(sw[w], ood, acc)
            r[f'prho_swf1_{w}'] = M.partial_spearman(swf1[w], oodf1, f1)
            rr, ww = M.who_was_right(sw[w], acc, ood); r[f'right_{w}'] = rr; r[f'wrong_{w}'] = ww
            r[f'regret_sw_{w}'] = M.regret(sw[w], ood)
        recs.append(r)
    TESTPRED = {k: (yt, np.array(preds_t[k])) for k, (Xt, yt) in tests.items()}
    if DUMP is not None:                                   # model-level scores for later analyses (no rng use: results unchanged)
        cls = {w: M.class_aware_weights(SIMF[w](D), yid) for w in W}
        base = dict(acc_id=acc, f1_id=f1, bal_id=bal)
        for w in W:
            base[f'sw_{w}'] = sw[w]; base[f'swf1_{w}'] = swf1[w]
            base[f'clssw_{w}'] = np.array([M.scores(yid, q, cls[w])['acc'] for q in P])
            base[f'swbal_{w}'] = np.array([M.sw_balanced(yid, q, W[w]) for q in P])
            cw = M.combined_weights(SIMF[w](D), yid, 0.5); base[f'comb_{w}'] = np.array([M.scores(yid, q, cw)['acc'] for q in P])
        for k, (yt, Q) in TESTPRED.items():
            for i in range(len(P)):
                row = dict(seed=seed, test=k, model=i, ood_acc=float((Q[i] == yt).mean()), ood_f1=M.scores(yt, Q[i])['f1'], ood_pos=float(yt.mean()))
                row.update({c: float(v[i]) for c, v in base.items()}); DUMP.append(row)
    for w in W: recs[0][f'neff_{w}'] = M.n_eff(W[w])
    recs[0]['id_pos_rate'] = float(yid.mean())
    return recs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--seeds', type=int, default=20)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    data = {st: load_state(st) for st in [SOURCE] + TARGETS}
    print('loaded', {k: len(v[1]) for k, v in data.items()}, f'({time.time() - t0:.0f}s)', flush=True)
    allr = []
    for s in range(a.seeds):
        allr += run_seed(s, data); print(f'seed {s} ({time.time() - t0:.0f}s)', flush=True)
        pd.DataFrame(allr).to_csv(os.path.join(a.out, 'e3_per_seed.csv'), index=False)
    df = pd.DataFrame(allr)
    base = df[df.test == 'CA_fresh'].set_index('seed')
    summ = {}
    for k, q in df.groupby('test'):
        q = q.set_index('seed'); e = dict(pos_rate=float(q.pos_rate.mean()), rho_acc=M.boot_ci(q.rho_acc),
                                          prho_bal=M.boot_ci(q.prho_bal), prho_perm=M.boot_ci(q.prho_perm), regret_acc=M.boot_ci(q.regret_acc))
        for w in WIDTHS:
            e[f'prho_sw_{w}'] = M.boot_ci(q[f'prho_sw_{w}']); e[f'prho_swf1_{w}'] = M.boot_ci(q[f'prho_swf1_{w}'])
            e[f'gain_sw_{w}'] = M.boot_ci(q[f'prho_sw_{w}'] - base[f'prho_sw_{w}'])
            e[f'right_share_{w}'] = float(q[f'right_{w}'].sum() / max(1, q[f'right_{w}'].sum() + q[f'wrong_{w}'].sum()))
            e[f'regret_sw_{w}'] = M.boot_ci(q[f'regret_sw_{w}'])
        summ[k] = e
    oth = df[df.test != 'CA_fresh']
    pooled = {}
    for w in WIDTHS:
        g = oth.groupby('seed')[f'prho_sw_{w}'].mean() - base[f'prho_sw_{w}']
        pooled[f'gain_sw_{w}'] = M.boot_ci(g); pooled[f'prho_sw_{w}'] = M.boot_ci(oth.groupby('seed')[f'prho_sw_{w}'].mean())
        pooled[f'right_share_{w}'] = float(oth[f'right_{w}'].sum() / max(1, oth[f'right_{w}'].sum() + oth[f'wrong_{w}'].sum()))
    st = pd.DataFrame({k: dict(gain=summ[k]['gain_sw_g0.4'][0], dpos=abs(summ[k]['pos_rate'] - float(df.id_pos_rate.dropna().mean()))) for k in TARGETS}).T
    pooled['spearman_gain_vs_label_shift'] = float(st.gain.corr(st.dpos, method='spearman'))
    summ['pooled_11_states'] = pooled
    summ['neff'] = {w: float(df[f'neff_{w}'].dropna().mean()) for w in WIDTHS}
    json.dump(summ, open(os.path.join(a.out, 'e3_summary.json'), 'w'), indent=1)
    print(f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
