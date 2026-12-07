"""H3: does SW-H reward hard items on real data? (protocol: knowledgebase.md 2.25, fixed before running)
Hardness for the truth is reference-pool hardness (share of other models that err), independent of the kernel.
Usage: python3 h3_hardpairs.py E2C_DATA_DIR E3G_DATA_DIR OUTDIR"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import sw_metrics as M
import e1_synthetic as E
import e2_redundancy as R

warnings.filterwarnings('ignore')
SEEDS, BETA, FRAC_S1, FRAC_HARD, THRS = 20, 2.0, .10, .20, (0.005, 0.01, 0.02)
PRIMARY_THR = 0.01


def tab_clean(X, y, seed):
    """Clean test predictions exactly as e2_redundancy.run_split (same rng order)."""
    rng = np.random.default_rng(seed)
    if len(y) > R.MAX_ROWS:
        keep = rng.choice(len(y), R.MAX_ROWS, replace=False); X, y = X[keep], y[keep]
    X = X[:, rng.permutation(X.shape[1])]
    n_test = min(int(.4 * len(y)), R.MAX_TEST)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=n_test, stratify=y, random_state=seed)
    imp = SimpleImputer(strategy='median').fit(Xtr); mu, sd = imp.transform(Xtr).mean(0), imp.transform(Xtr).std(0) + 1e-12
    T = lambda A: (imp.transform(A) - mu) / sd
    Ztr, Zte = T(Xtr), T(Xte)
    preds = []
    for name, est, feats, nsub in E.zoo(X.shape[1], seed):
        idx = rng.choice(len(ytr), min(nsub, len(ytr)), replace=False) if nsub else slice(None)
        f = (lambda Z: Z) if feats is None else (lambda Z, fs=feats: Z[:, fs])
        try:
            est.fit(f(Ztr)[idx], ytr[idx]); preds.append(est.predict(f(Zte)))
        except Exception:
            pass
    return Zte, yte, np.array(preds)


def weights(emb, y, copy_w, plain_w):
    Sc, Sh = M.gaussian_sim(emb, copy_w), M.gaussian_sim(emb, .4)
    h = M.hardness(Sh, y)
    return {'SW-H': M.two_kernel_weights(Sc, Sh, y, BETA, 'boundary'), 'SW-H linear': M.two_kernel_weights(Sc, Sh, y, BETA, 'linear'),
            'hardness only': 1 + BETA * 2 * np.minimum(h, 1 - h), 'plain SW': M.weights_from_sim(M.gaussian_sim(emb, plain_w))}


def scores_of(P, y, W):
    out = {'accuracy': (P == y).mean(1), 'balanced accuracy': np.array([M.balanced_acc(y, p) for p in P])}
    for k, w in W.items():
        out[k] = np.array([(w * (p == y)).sum() / w.sum() for p in P])
    return out


def s1(y, P, W, rng, K):
    err = (P != y).mean(0); n = len(y); k = int(round(FRAC_S1 * n))
    order = np.argsort(err + 1e-9 * rng.random(n))                # random tie-break
    def wrong(idx):
        p = y.copy(); p[idx] = (y[idx] + 1) % K; return p
    pE = wrong(order[-k:]); pH = wrong(rng.choice(order[:n // 2], k, replace=False))
    return {s: float(v[1] - v[0]) for s, v in scores_of(np.array([pE, pH]), y, W).items()}


def s2(y, P, S, truth_extra=None):
    """Agreement of each score with the truth on close pairs; returns {thr: {score: share}} and pair counts."""
    m = len(P); Err = (P != y).astype(float); tot = Err.sum(0); acc = S['accuracy']
    res = {}
    for thr in THRS:
        agree = {k: [] for k in S}; agree_x = {k: [] for k in S}
        for a in range(m):
            for b in range(a + 1, m):
                if abs(acc[a] - acc[b]) > thr:
                    continue
                r = (tot - Err[a] - Err[b]) / (m - 2); hard = np.argsort(-r)[:int(round(FRAC_HARD * len(y)))]
                t = np.sign((P[a][hard] == y[hard]).mean() - (P[b][hard] == y[hard]).mean())
                tx = np.sign(truth_extra[a] - truth_extra[b]) if truth_extra is not None else 0
                for k, v in S.items():
                    sg = np.sign(v[a] - v[b]); val = lambda tt: 0.5 if sg == 0 else float(sg == tt)
                    if t != 0: agree[k].append(val(t))
                    if tx != 0: agree_x[k].append(val(tx))
        res[thr] = dict(hard={k: (np.mean(v) if v else np.nan) for k, v in agree.items()}, n_hard=len(agree['accuracy']),
                        extra={k: (np.mean(v) if v else np.nan) for k, v in agree_x.items()}, n_extra=len(agree_x['accuracy']))
    return res


def rows_for(pool, seed, y, P, W, K, rng, extra=None):
    out = []
    for k, v in s1(y, P, W, rng, K).items():
        out.append(dict(pool=pool, seed=seed, test='S1', thr=np.nan, score=k, value=v))
    for thr, d in s2(y, P, scores_of(P, y, W), extra).items():
        for k in d['hard']:
            out.append(dict(pool=pool, seed=seed, test='S2', thr=thr, score=k, value=d['hard'][k], n=d['n_hard']))
            if extra is not None:
                out.append(dict(pool=pool, seed=seed, test='S3', thr=thr, score=k, value=d['extra'][k], n=d['n_extra']))
    return out


def unit(A):
    A = np.asarray(A, float); return A / np.linalg.norm(A, axis=1, keepdims=True)


def main(cdir, wdir, out):
    os.makedirs(out, exist_ok=True); rows = []; t0 = time.time()
    for ds in ['cancer', 'heart', 'diabetes', 'spambase', 'phoneme', 'magic']:
        X, y = R.load(ds)
        for seed in range(SEEDS):
            Z, yt, P = tab_clean(X, y, seed)
            rows += rows_for(ds, seed, yt, P, weights(Z, yt, .02, .4), 2, np.random.default_rng(10_000 + seed))
        print(f'{ds} done ({time.time() - t0:.0f}s)', flush=True)
    z = np.load(os.path.join(cdir, 'preds.npz')); yc = z['y_pool'].astype(int); Pc = z['pred_pool'].astype(int)
    Ec = unit(np.load(os.path.join(cdir, 'emb_dinov2.npz'))['pool'])
    for seed in range(SEEDS):
        idt = np.random.default_rng(seed).choice(len(yc), 2000, replace=False)       # same first draw as e2c / h2
        rows += rows_for('cifar', seed, yc[idt], Pc[:, idt], weights(Ec[idt], yc[idt], .2, .2), 10, np.random.default_rng(10_000 + seed))
    print(f'cifar done ({time.time() - t0:.0f}s)', flush=True)
    z = np.load(os.path.join(wdir, 'preds.npz')); yw, Pw, gw = z['y_pool'].astype(int), z['pred_pool'].astype(int), z['g_pool'].astype(int)
    Ew = unit(np.load(os.path.join(wdir, 'emb_dinov2.npz'))['pool'])
    for seed in range(SEEDS):
        idt, _ = train_test_split(np.arange(len(yw)), test_size=.5, stratify=gw, random_state=seed)   # as e3g
        yi, Pi, gi = yw[idt], Pw[:, idt], gw[idt]
        wg = np.array([min((p[gi == c] == yi[gi == c]).mean() for c in np.unique(gi)) for p in Pi])
        rows += rows_for('waterbirds', seed, yi, Pi, weights(Ew[idt], yi, .2, .2), 2, np.random.default_rng(10_000 + seed), wg)
    print(f'waterbirds done ({time.time() - t0:.0f}s)', flush=True)

    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, 'h3_per_seed.csv'), index=False)
    tab = ['cancer', 'heart', 'diabetes', 'spambase', 'phoneme', 'magic']
    S = {'S1': {}, 'S2': {}, 'S3': {}}
    s1d = df[df.test == 'S1']
    for (pool, sc), q in s1d.groupby(['pool', 'score']):
        S['S1'].setdefault(pool, {})[sc] = dict(gap=M.boot_ci(q.value), wins=int((q.value > 0).sum()))
    for test in ['S2', 'S3']:
        d = df[df.test == test]
        for thr, dq in d.groupby('thr'):
            e = {}
            grp = dq.assign(group=np.where(dq.pool.isin(tab), 'tabular', dq.pool))
            for (g, sc), q in grp.groupby(['group', 'score']):
                per = q.groupby('seed').value.mean().dropna()          # tabular: mean over the six sets per seed
                e.setdefault(g, {})[sc] = M.boot_ci(per) if len(per) else None
                e[g]['_pairs_per_seed'] = float(q[q.score == 'accuracy'].n.mean()) if 'n' in q else None
            for ds in tab:
                q = dq[(dq.pool == ds) & (dq.score == 'SW-H')]
                if len(q): e.setdefault('per_dataset_SW-H', {})[ds] = float(q.value.mean())
            S[test][str(thr)] = e
    p = str(PRIMARY_THR)
    S['predictions'] = dict(
        S1_all=bool(all(S['S1'][pool]['SW-H']['wins'] >= 19 for pool in tab + ['cifar', 'waterbirds'])),
        S1_per_pool={pool: S['S1'][pool]['SW-H']['wins'] for pool in tab + ['cifar', 'waterbirds']},
        S2={g: bool(S['S2'][p][g]['SW-H'][1] > .5) for g in ['tabular', 'cifar', 'waterbirds']},
        S3=bool(S['S3'][p]['waterbirds']['SW-H'][1] > .5))
    json.dump(S, open(os.path.join(out, 'h3_summary.json'), 'w'), indent=1)
    f = lambda v: 'n/a' if v is None else f'{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]'
    print('\nS1 constructed pairs (gap H - E, wins of 20):')
    for pool in tab + ['cifar', 'waterbirds']:
        print(f'  {pool:10s}', '  '.join(f'{sc} {S["S1"][pool][sc]["gap"][0]:+.4f} ({S["S1"][pool][sc]["wins"]})' for sc in S['S1'][pool]))
    for test in ['S2', 'S3']:
        for thr, e in S[test].items():
            print(f'\n{test} |acc diff| <= {float(thr) * 100:.1f} points:')
            for g in ['tabular', 'cifar', 'waterbirds']:
                if g in e:
                    print(f'  {g:10s} pairs/seed {e[g].get("_pairs_per_seed")}:', '  '.join(f'{sc} {f(v)}' for sc, v in e[g].items() if not sc.startswith('_')))
    print('\npredictions:', S['predictions'])


if __name__ == '__main__':
    main(*sys.argv[1:4])
