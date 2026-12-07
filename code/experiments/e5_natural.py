"""E5 — natural redundancy. Protocol: knowledgebase.md section 2.21 (written before any model scores were computed).

KDD Cup 99: exact duplicate records; reference = one vote per distinct record.
Diabetes 130 hospitals: several visits per patient; reference = one vote per patient.
SW-F1 is not told which items belong together. Outcome: Kendall tau of each score's model ranking with the reference ranking.
Usage: python3 e5_natural.py OUTDIR [--seeds 20] [--only kdd|diabetes]
"""
import argparse, json, os, time, warnings
import numpy as np, pandas as pd
import sw_metrics as M
import e1_synthetic as E
import e3b_covariate as B

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
N_TEST, N_TRAIN = 2000, 4000
WIDTHS, LAMS = [0.4, 0.2], {'combined': 0.5, 'plain': 1.0, 'class-aware': 0.0}
PRIMARY = 'combined 0.4'


def load(name):
    """returns X (DataFrame), y, group id per row (duplicate key or patient), numeric cols, categorical cols, group sampling flag"""
    if name == 'kdd':
        from sklearn.datasets import fetch_kddcup99
        b = fetch_kddcup99(percent10=True, as_frame=True, data_home=os.path.join(HERE, 'data', 'kdd'))
        X = b.data.copy(); cat = ['protocol_type', 'service', 'flag']; num = [c for c in X.columns if c not in cat]
        for c in cat: X[c] = X[c].astype(str)
        X[num] = X[num].astype(float)
        y = (~b.target.astype(str).str.contains('normal')).astype(int).to_numpy()
        grp = pd.util.hash_pandas_object(X.astype(str), index=False).to_numpy()
        return X.reset_index(drop=True), y, grp, num, cat, False
    X, y, _, num, cat = B.load_task('readmission')
    pid = pd.read_csv(os.path.join(HERE, 'data', 'uci_diabetes', 'diabetic_data.csv'), usecols=['patient_nbr']).patient_nbr.to_numpy()
    return X, y, pid, num, cat, True


def gower(enc, X):
    """Gower distance (as e3b Encoder.gower), accumulated feature by feature to save memory."""
    R = ((X[enc.num].fillna(enc.med) - enc.lo) / (enc.hi - enc.lo + 1e-12)).clip(0, 1).to_numpy()
    D = np.zeros((len(X), len(X)))
    for k in range(R.shape[1]): D += np.abs(R[:, k][:, None] - R[:, k][None, :])
    for c in enc.cat:
        v = X[c].astype(str).to_numpy(); D += (v[:, None] != v[None, :])
    return D / (len(enc.num) + len(enc.cat))


def split(y, grp, by_group, rng):
    if not by_group:
        p = rng.permutation(len(y)); return p[:N_TEST], p[N_TEST:N_TEST + N_TRAIN]
    order = rng.permutation(np.unique(grp)); rows = pd.Series(np.arange(len(grp))).groupby(grp).apply(list)
    te, tr, k = [], [], 0
    while len(te) < N_TEST: te += rows[order[k]]; k += 1
    while len(tr) < N_TRAIN: tr += rows[order[k]]; k += 1
    return np.array(te), np.array(tr)


def run_seed(name, seed, X, y, grp, num, cat, by_group):
    rng = np.random.default_rng(seed)
    te, tr = split(y, grp, by_group, rng)
    enc = B.Encoder(X.iloc[tr], num, cat)
    Ztr, ytr, Zte, yte = enc.model(X.iloc[tr]), y[tr], enc.model(X.iloc[te]), y[te]
    P = []
    for mname, est, feats, nsub in E.zoo(len(num), seed):
        if feats is not None: feats = [int(rng.integers(len(num)))]
        sub = rng.choice(len(ytr), nsub, replace=False) if nsub else slice(None)
        f = (lambda Z: Z) if feats is None else (lambda Z, fs=feats: Z[:, fs])
        try:
            est.fit(f(Ztr)[sub], ytr[sub])
        except ValueError:                                     # a small subsample with one class
            continue
        P.append(est.predict(f(Zte)))
    P = np.array(P)
    g = grp[te]; cnt = pd.Series(g).map(pd.Series(g).value_counts()).to_numpy(); wref = 1.0 / cnt
    f1 = np.array([M.scores(yte, q)['f1'] for q in P]); acc = (P == yte).mean(1)
    rf1 = np.array([M.scores(yte, q, wref)['f1'] for q in P]); racc = np.array([M.scores(yte, q, wref)['acc'] for q in P])
    D = gower(enc, X.iloc[te])
    r = dict(dataset=name, seed=seed, n_models=len(P), n_test=len(te), n_distinct=int(len(np.unique(g))), pos_rate=float(yte.mean()),
             n_eff_ref_frac=M.n_eff(wref) / len(te), tau_f1_ref=M.kendall(f1, rf1), tau_acc_ref=M.kendall(acc, racc),
             regret_f1=M.regret(f1, rf1))
    for m in WIDTHS:
        S = B.sim_gauss(D, m)
        for lab, lam in LAMS.items():
            w = M.combined_weights(S, yte, lam); k = f'{lab} {m}'
            s = [M.scores(yte, q, w) for q in P]; sf1 = np.array([x['f1'] for x in s]); sacc = np.array([x['acc'] for x in s])
            r[f'tau_swf1_ref|{k}'] = M.kendall(sf1, rf1); r[f'tau_swacc_ref|{k}'] = M.kendall(sacc, racc)
            r[f'dtau_f1|{k}'] = r[f'tau_swf1_ref|{k}'] - r['tau_f1_ref']; r[f'dtau_acc|{k}'] = r[f'tau_swacc_ref|{k}'] - r['tau_acc_ref']
            r[f'tau_f1_swf1|{k}'] = M.kendall(f1, sf1); r[f'n_eff_frac|{k}'] = M.n_eff(w) / len(te); r[f'regret_swf1|{k}'] = M.regret(sf1, rf1)
            # share of the test's weight that a distinct case receives, vs the reference: how close SW gets to one vote per case
            r[f'wcorr_ref|{k}'] = float(np.corrcoef(w / w.sum(), wref / wref.sum())[0, 1])
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--seeds', type=int, default=20); ap.add_argument('--only')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time(); rows = []
    for name in ([a.only] if a.only else ['kdd', 'diabetes']):
        X, y, grp, num, cat, by_group = load(name)
        for s in range(a.seeds):
            rows.append(run_seed(name, s, X, y, grp, num, cat, by_group)); print(f'{name} seed {s} ({time.time() - t0:.0f}s)', flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, 'e5_per_seed.csv'), index=False)
    df = pd.DataFrame(rows); summ = {}
    keys = [f'{lab} {m}' for m in WIDTHS for lab in LAMS]
    for name, q in df.groupby('dataset'):
        e = {k: M.boot_ci(q[k]) for k in ['tau_f1_ref', 'tau_acc_ref', 'n_eff_ref_frac', 'n_distinct', 'regret_f1']}
        for k in keys:
            e[k] = {c: M.boot_ci(q[f'{c}|{k}']) for c in ['dtau_f1', 'dtau_acc', 'tau_swf1_ref', 'tau_f1_swf1', 'n_eff_frac', 'regret_swf1', 'wcorr_ref']}
        e['predictions'] = dict(primary_dtau_f1_gt0=e[PRIMARY]['dtau_f1'][1] > 0, premise_tau_f1_ref_lt_0_95=e['tau_f1_ref'][0] < 0.95)
        summ[name] = e
    json.dump(summ, open(os.path.join(a.out, 'e5_summary.json'), 'w'), indent=1, default=bool)
    f = lambda v: f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'
    for name, e in summ.items():
        print(f"\n{name}: tau(F1, ref) {e['tau_f1_ref'][0]:.3f}  tau(acc, ref) {e['tau_acc_ref'][0]:.3f}  distinct {e['n_distinct'][0]:.0f}/{N_TEST}  ref N_eff/n {e['n_eff_ref_frac'][0]:.2f}")
        for k in keys:
            v = e[k]; print(f"  {k:18s} dtau F1 {f(v['dtau_f1'])}  dtau acc {f(v['dtau_acc'])}  tau(F1,SW-F1) {v['tau_f1_swf1'][0]:.2f}  N_eff/n {v['n_eff_frac'][0]:.2f}  w~ref r {v['wcorr_ref'][0]:.2f}")
        print('  predictions:', e['predictions'])
    print(f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
