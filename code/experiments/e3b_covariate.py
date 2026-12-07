"""E3b — covariate shifts defined by an input attribute (TableShift-style domains). Protocol: knowledgebase.md section 2.13.

Because the domain is a function of x (the split attribute is a model input), P(y|x) is the same in both domains:
the shift is a pure covariate (X) shift by construction.
Tasks: pubcov (ACS public coverage, split disability), employment (ACS employment, split education),
       readmission (UCI diabetes 130 hospitals, split admission source = ER), hypertension (BRFSS 2015, split BMI category).
Usage: python3 e3b_covariate.py OUTDIR --task NAME [--seeds 20];  python3 e3b_covariate.py OUTDIR --pool
"""
import argparse, json, os, time, warnings
import numpy as np, pandas as pd
import sw_metrics as M
import e1_synthetic as E

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
N_TRAIN, N_ID, N_FRESH, N_OOD = 4000, 1000, 2000, 2000
TASKS = ['pubcov', 'employment', 'readmission', 'hypertension']


# ---------------------------------------------------------------- data: returns X (DataFrame), y, ood mask, numeric cols, categorical cols
def load_task(task):
    if task in ('pubcov', 'employment'):
        from folktables import ACSDataSource, ACSPublicCoverage, ACSEmployment
        src = ACSDataSource(survey_year='2018', horizon='1-Year', survey='person', root_dir=os.path.join(HERE, 'data', 'acs'))
        raw = src.get_data(states=['CA', 'TX', 'NY', 'FL', 'IL', 'PA', 'OH', 'WA', 'GA', 'MS', 'SD', 'PR'], download=False)
        if task == 'pubcov':
            X, y, _ = ACSPublicCoverage.df_to_pandas(raw)
            num = ['AGEP', 'PINCP', 'SCHL']; ood = (X.DIS == 1).to_numpy()
        else:
            X, y, _ = ACSEmployment.df_to_pandas(raw)
            keep = ((X.AGEP >= 18) & (X.AGEP <= 62)).to_numpy(); X, y = X[keep], y[keep]
            num = ['AGEP', 'SCHL']; ood = (X.SCHL <= 15).to_numpy()          # no high-school diploma
        cat = [c for c in X.columns if c not in num]
        return X.reset_index(drop=True), y.iloc[:, 0].astype(int).to_numpy(), ood, num, cat
    if task == 'readmission':
        d = pd.read_csv(os.path.join(HERE, 'data', 'uci_diabetes', 'diabetic_data.csv'), na_values='?')
        d['age_n'] = d.age.str.extract(r'\[(\d+)').astype(float)[0] / 10
        num = ['age_n', 'time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications',
               'number_outpatient', 'number_emergency', 'number_inpatient', 'number_diagnoses']
        cat = ['race', 'gender', 'admission_type_id', 'discharge_disposition_id', 'admission_source_id',
               'A1Cresult', 'max_glu_serum', 'insulin', 'metformin', 'change', 'diabetesMed']
        y = (d.readmitted == '<30').astype(int).to_numpy(); ood = (d.admission_source_id == 7).to_numpy()
        return d[num + cat].reset_index(drop=True), y, ood, num, cat
    if task == 'hypertension':
        d = pd.read_csv(os.path.join(HERE, 'data', 'brfss', 'brfss2015_subset.csv'))
        d = d[d._AGEG5YR.between(7, 13) & d._RFHYPE5.isin([1, 2]) & d._BMI5CAT.notna()].copy()
        for c, bad in [('EDUCA', [9]), ('INCOME2', [77, 99]), ('GENHLTH', [7, 9])]: d.loc[d[c].isin(bad), c] = np.nan
        for c in ['PHYSHLTH', 'MENTHLTH']: d.loc[d[c] == 88, c] = 0; d.loc[d[c].isin([77, 99]), c] = np.nan
        num = ['_AGEG5YR', 'EDUCA', 'INCOME2', 'GENHLTH', 'PHYSHLTH', 'MENTHLTH']
        cat = ['SEX', '_RACE', 'SMOKE100', 'EXERANY2', 'DIABETE3', 'MEDCOST', 'CHECKUP1', '_BMI5CAT']
        y = (d._RFHYPE5 == 2).astype(int).to_numpy(); ood = d._BMI5CAT.isin([3, 4]).to_numpy()
        return d[num + cat].reset_index(drop=True), y, ood, num, cat
    raise ValueError(task)


class Encoder:
    def __init__(self, X, num, cat):
        self.num, self.cat = num, cat
        self.med = X[num].median(); Xn = X[num].fillna(self.med)
        self.mu, self.sd = Xn.mean(), Xn.std() + 1e-9
        self.lo, self.hi = Xn.min(), Xn.max()
        self.levels = {c: list(X[c].astype(str).value_counts().index[:30]) for c in cat}   # top-30 levels; rest -> all zeros
    def model(self, X):
        parts = [((X[self.num].fillna(self.med) - self.mu) / self.sd).to_numpy()]
        for c in self.cat:
            v = X[c].astype(str).to_numpy(); parts.append((v[:, None] == np.array(self.levels[c])[None, :]).astype(float))
        return np.hstack(parts)
    def gower(self, X):
        R = ((X[self.num].fillna(self.med) - self.lo) / (self.hi - self.lo + 1e-12)).clip(0, 1).to_numpy()
        D = np.abs(R[:, None, :] - R[None, :, :]).sum(-1)
        for c in self.cat:
            v = X[c].astype(str).to_numpy(); D += (v[:, None] != v[None, :])
        return D / (len(self.num) + len(self.cat))


def sim_gauss(D, mult):
    med = np.median(D[np.triu_indices(len(D), 1)])
    return np.exp(-D ** 2 / (2 * (mult * med) ** 2))


WIDTHS = {'g0.4': .4, 'g1.0': 1.0}
SIMF = {w: (lambda D, m=m: sim_gauss(D, m)) for w, m in WIDTHS.items()}
DUMP = None


def run_seed(seed, X, y, ood, num, cat):
    rng = np.random.default_rng(seed)
    idd, odd = np.where(~ood)[0], np.where(ood)[0]
    p = rng.permutation(idd); tr, te, fr = p[:N_TRAIN], p[N_TRAIN:N_TRAIN + N_ID], p[N_TRAIN + N_ID:N_TRAIN + N_ID + N_FRESH]
    oo = rng.choice(odd, min(N_OOD, len(odd)), replace=False)
    enc = Encoder(X.iloc[tr], num, cat)
    Ztr, ytr = enc.model(X.iloc[tr]), y[tr]
    Zid, yid = enc.model(X.iloc[te]), y[te]
    tests = {'fresh_id': fr, 'ood': oo}
    Zt = {k: enc.model(X.iloc[v]) for k, v in tests.items()}
    P, Pt = [], {k: [] for k in tests}
    for name, est, feats, nsub in E.zoo(len(num), seed):
        if feats is not None: feats = [int(rng.integers(len(num)))]
        sub = rng.choice(len(ytr), nsub, replace=False) if nsub else slice(None)
        f = (lambda Z: Z) if feats is None else (lambda Z, fs=feats: Z[:, fs])
        try:
            est.fit(f(Ztr)[sub], ytr[sub])
        except ValueError:                                            # a 200-point subsample with one class
            continue
        P.append(est.predict(f(Zid)))
        for k in tests: Pt[k].append(est.predict(f(Zt[k])))
    P = np.array(P); D = enc.gower(X.iloc[te])
    W = {w: M.weights_from_sim(sim_gauss(D, m)) for w, m in WIDTHS.items()}
    acc = (P == yid).mean(1); f1 = np.array([M.scores(yid, q)['f1'] for q in P]); bal = np.array([M.balanced_acc(yid, q) for q in P])
    sw = {w: np.array([M.scores(yid, q, W[w])['acc'] for q in P]) for w in W}
    swf1 = {w: np.array([M.scores(yid, q, W[w])['f1'] for q in P]) for w in W}
    perm = [np.array([M.scores(yid, q, rng.permutation(W['g0.4']))['acc'] for q in P]) for _ in range(10)]
    recs = []
    for k, idx in tests.items():
        yt = y[idx]; Q = np.array(Pt[k]); o = (Q == yt).mean(1); of1 = np.array([M.scores(yt, q)['f1'] for q in Q])
        r = dict(seed=seed, test=k, n_models=len(P), pos_rate=float(yt.mean()), id_pos_rate=float(yid.mean()),
                 rho_acc=float(pd.Series(acc).corr(pd.Series(o), method='spearman')),
                 prho_bal=M.partial_spearman(bal, o, acc), prho_perm=float(np.nanmean([M.partial_spearman(q, o, acc) for q in perm])),
                 regret_acc=M.regret(acc, o), neff=M.n_eff(W['g0.4']))
        for w in W:
            r[f'prho_sw_{w}'] = M.partial_spearman(sw[w], o, acc); r[f'prho_swf1_{w}'] = M.partial_spearman(swf1[w], of1, f1)
            rr, ww = M.who_was_right(sw[w], acc, o); r[f'right_{w}'] = rr; r[f'wrong_{w}'] = ww; r[f'regret_sw_{w}'] = M.regret(sw[w], o)
        recs.append(r)
    TESTPRED = {k: (y[idx], np.array(Pt[k])) for k, idx in tests.items()}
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
    return recs


def summarise(df):
    base = df[df.test == 'fresh_id'].set_index('seed'); q = df[df.test == 'ood'].set_index('seed')
    e = dict(pos_rate_id=float(base.pos_rate.mean()), pos_rate_ood=float(q.pos_rate.mean()), rho_acc_ood=M.boot_ci(q.rho_acc),
             rho_acc_fresh=M.boot_ci(base.rho_acc), prho_bal=M.boot_ci(q.prho_bal), prho_perm=M.boot_ci(q.prho_perm),
             regret_acc=M.boot_ci(q.regret_acc), n_models=float(q.n_models.mean()), neff=float(q.neff.mean()))
    for w in WIDTHS:
        e[f'prho_sw_{w}'] = M.boot_ci(q[f'prho_sw_{w}']); e[f'prho_sw_fresh_{w}'] = M.boot_ci(base[f'prho_sw_{w}'])
        e[f'gain_sw_{w}'] = M.boot_ci(q[f'prho_sw_{w}'] - base[f'prho_sw_{w}'])
        e[f'gain_swf1_{w}'] = M.boot_ci(q[f'prho_swf1_{w}'] - base[f'prho_swf1_{w}'])
        e[f'right_ood_{w}'] = float(q[f'right_{w}'].sum() / max(1, q[f'right_{w}'].sum() + q[f'wrong_{w}'].sum()))
        e[f'right_fresh_{w}'] = float(base[f'right_{w}'].sum() / max(1, base[f'right_{w}'].sum() + base[f'wrong_{w}'].sum()))
        e[f'regret_sw_{w}'] = M.boot_ci(q[f'regret_sw_{w}'])
    return e


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--task'); ap.add_argument('--seeds', type=int, default=20); ap.add_argument('--pool', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.pool:
        dfs = {t: pd.read_csv(os.path.join(a.out, f'e3b_{t}_per_seed.csv')) for t in TASKS if os.path.exists(os.path.join(a.out, f'e3b_{t}_per_seed.csv'))}
        summ = {t: summarise(d) for t, d in dfs.items()}
        pooled = {}
        for w in WIDTHS:
            g = pd.concat([(d[d.test == 'ood'].set_index('seed')[f'prho_sw_{w}'] - d[d.test == 'fresh_id'].set_index('seed')[f'prho_sw_{w}']).rename(t) for t, d in dfs.items()], axis=1)
            pooled[f'gain_sw_{w}'] = M.boot_ci(g.mean(1)); pooled[f'tasks_positive_{w}'] = int((g.mean(0) > 0).sum())
            pooled[f'right_ood_{w}'] = float(np.mean([summ[t][f'right_ood_{w}'] for t in dfs])); pooled[f'right_fresh_{w}'] = float(np.mean([summ[t][f'right_fresh_{w}'] for t in dfs]))
        summ['pooled'] = pooled; summ['tasks'] = list(dfs)
        json.dump(summ, open(os.path.join(a.out, 'e3b_summary.json'), 'w'), indent=1); print(json.dumps(pooled, indent=1)); return
    t0 = time.time(); X, y, ood, num, cat = load_task(a.task)
    print(f'{a.task}: n={len(y)} ID={int((~ood).sum())} OOD={int(ood.sum())} pos ID={y[~ood].mean():.2f} OOD={y[ood].mean():.2f} num={len(num)} cat={len(cat)} ({time.time() - t0:.0f}s)', flush=True)
    allr = []
    for s in range(a.seeds):
        allr += run_seed(s, X, y, ood, num, cat); print(f'seed {s} ({time.time() - t0:.0f}s)', flush=True)
        pd.DataFrame(allr).to_csv(os.path.join(a.out, f'e3b_{a.task}_per_seed.csv'), index=False)


if __name__ == '__main__':
    main()
