"""H4: choosing the importance function (protocol: knowledgebase.md 2.26, fixed before running).
Reuses the H1 toy worlds, the H2 copy experiments and the H3 hard-item pairs with five candidate importance functions.
Usage: python3 h4_importance.py E2C_DATA_DIR E3G_DATA_DIR OUTDIR"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.special import logsumexp
import sw_metrics as M
import e2_redundancy as R
import h2_images as H
import h3_hardpairs as H3

warnings.filterwarnings('ignore')
VARS, BETA, SEEDS = ['L', 'B', 'RB', 'RC', 'MB'], 2.0, 20
TAB = ['cancer', 'heart', 'diabetes', 'spambase', 'phoneme', 'magic']


def vweights(emb, y, copy_w):
    Sc, Sh = M.gaussian_sim(emb, copy_w), M.gaussian_sim(emb, .4)
    wc = M.weights_from_sim(Sc)
    return {v: wc * (1 + BETA * M.importance(Sh, y, v)) for v in VARS}, wc


# ---------------------------------------------------------------- toy worlds (as h1_twokernel.py)
def world_A(r, n0=500, n1=500):
    X = np.vstack([r.normal([-1, 0], 1, (n0, 2)), r.normal([1, 0], 1, (n1, 2))]); y = np.r_[np.zeros(n0, int), np.ones(n1, int)]
    p1 = 1 / (1 + np.exp(-2 * X[:, 0])); return X, y, np.minimum(p1, 1 - p1)


def world_B(r, n=1000, d=8):
    shares = np.array([.70, .15, .10, .05]); C = r.uniform(-1.6, 1.6, (2, 4, d)); Xs, ys = [], []
    for c in (0, 1):
        k = r.choice(4, n // 2, p=shares); Xs.append(C[c, k] + r.normal(0, 1, (n // 2, d))); ys.append(np.full(n // 2, c))
    X, y = np.vstack(Xs), np.concatenate(ys)
    ll = np.stack([logsumexp(np.log(shares)[None] - .5 * ((X[:, None, :] - C[c][None]) ** 2).sum(-1), 1) for c in (0, 1)], 1)
    p1 = 1 / (1 + np.exp(ll[:, 0] - ll[:, 1])); return X, y, np.minimum(p1, 1 - p1)


def toy():
    res = {}
    for wn, wf in {'A': world_A, 'B': world_B}.items():
        wins = {v: 0 for v in VARS}; base, fl = [], {v: [] for v in VARS}
        for s in range(SEEDS):
            r = np.random.default_rng(1000 + s); X, y, bh = wf(r); o = np.argsort(bh)
            pE = y.copy(); pE[o[-100:]] ^= 1; pH = y.copy(); pH[r.choice(o[:500], 100, replace=False)] ^= 1
            W, _ = vweights(X, y, .02)
            for v in VARS:
                wins[v] += M.scores(y, pH, W[v])['acc'] > M.scores(y, pE, W[v])['acc']
            r = np.random.default_rng(1600 + s); X, y, _ = wf(r); flip = r.choice(1000, 50, replace=False); yn = y.copy(); yn[flip] ^= 1
            W, wc = vweights(X, yn, .02); base.append(wc[flip].sum() / wc.sum())
            for v in VARS:
                fl[v].append(W[v][flip].sum() / W[v].sum())
        res[wn] = dict(T4_wins=wins, noise_ratio={v: float(np.mean(fl[v]) / np.mean(base)) for v in VARS})
    return res


def cifar_noise(cdir):
    z = np.load(os.path.join(cdir, 'preds.npz')); y = z['y_pool'].astype(int)
    E = H.unit(np.load(os.path.join(cdir, 'emb_dinov2.npz'))['pool']); base, fl = [], {v: [] for v in VARS}
    for s in range(SEEDS):
        idt = np.random.default_rng(s).choice(len(y), 2000, replace=False); yi = y[idt].copy()
        r = np.random.default_rng(1700 + s); flip = r.choice(2000, 100, replace=False)
        yi[flip] = (yi[flip] + r.integers(1, 10, 100)) % 10
        W, wc = vweights(E[idt], yi, .2); base.append(wc[flip].sum() / wc.sum())
        for v in VARS:
            fl[v].append(W[v][flip].sum() / W[v].sum())
    return {v: float(np.mean(fl[v]) / np.mean(base)) for v in VARS}


def pairs(cdir, wdir):
    rows = []; t0 = time.time()
    for ds in TAB:
        X, y = R.load(ds)
        for seed in range(SEEDS):
            Z, yt, P = H3.tab_clean(X, y, seed)
            rows += H3.rows_for(ds, seed, yt, P, vweights(Z, yt, .02)[0], 2, np.random.default_rng(10_000 + seed))
        print(f'pairs {ds} ({time.time() - t0:.0f}s)', flush=True)
    z = np.load(os.path.join(cdir, 'preds.npz')); yc, Pc = z['y_pool'].astype(int), z['pred_pool'].astype(int)
    Ec = H.unit(np.load(os.path.join(cdir, 'emb_dinov2.npz'))['pool'])
    for seed in range(SEEDS):
        idt = np.random.default_rng(seed).choice(len(yc), 2000, replace=False)
        rows += H3.rows_for('cifar', seed, yc[idt], Pc[:, idt], vweights(Ec[idt], yc[idt], .2)[0], 10, np.random.default_rng(10_000 + seed))
    z = np.load(os.path.join(wdir, 'preds.npz')); yw, Pw, gw = z['y_pool'].astype(int), z['pred_pool'].astype(int), z['g_pool'].astype(int)
    Ew = H.unit(np.load(os.path.join(wdir, 'emb_dinov2.npz'))['pool'])
    from sklearn.model_selection import train_test_split
    for seed in range(SEEDS):
        idt, _ = train_test_split(np.arange(len(yw)), test_size=.5, stratify=gw, random_state=seed)
        rows += H3.rows_for('waterbirds', seed, yw[idt], Pw[:, idt], vweights(Ew[idt], yw[idt], .2)[0], 2, np.random.default_rng(10_000 + seed))
    print(f'pairs images ({time.time() - t0:.0f}s)', flush=True)
    return pd.DataFrame(rows)


def copies_tab():
    R.WIDTHS = {v: (lambda Z, yy, v=v: vweights(Z, yy, .02)[0][v]) for v in VARS}
    recs = []
    for ds in TAB:
        X, y = R.load(ds)
        for s in range(SEEDS):
            for r in R.run_split(X, y, s):
                r['dataset'] = ds; recs.append(r)
        print(f'copies {ds}', flush=True)
    return pd.DataFrame(recs)


def main(cdir, wdir, out):
    os.makedirs(out, exist_ok=True)
    T = toy(); print('toy', T, flush=True)
    CN = cifar_noise(cdir); print('cifar noise', CN, flush=True)
    dp = pairs(cdir, wdir); dp.to_csv(os.path.join(out, 'h4_pairs_per_seed.csv'), index=False)
    dt = copies_tab(); dt.to_csv(os.path.join(out, 'h4_copies_tab_per_seed.csv'), index=False)
    H.weight_set = lambda emb, y: {f'dinov2 {v}': w for v, w in vweights(emb['dinov2'], y, .2)[0].items()}
    dc, _ = H.part_cifar(cdir); dc.to_csv(os.path.join(out, 'h4_copies_cifar_per_seed.csv'), index=False)
    dw, _, _ = H.part_waterbirds(wdir); dw.to_csv(os.path.join(out, 'h4_waterbirds_per_seed.csv'), index=False)

    S = {'toy': T, 'cifar_noise_ratio': CN, 'variants': {}}
    s1 = dp[dp.test == 'S1']; s2 = dp[(dp.test == 'S2') & (dp.thr == 0.01)]
    acc2 = s2[s2.score == 'accuracy'].set_index(['pool', 'seed']).value
    pt = dt[dt.scenario == 'targeted']; pt3 = pt[pt.copies == 3]; cl = dt[dt.scenario == 'clean']
    ct3 = dc[(dc.scenario == 'targeted') & (dc.copies == 3)]
    for v in VARS:
        e = {}
        e['S1_wins'] = {p: int((q.value > 0).sum()) for p, q in s1[s1.score == v].groupby('pool')}
        d = s2[s2.score == v].set_index(['pool', 'seed']).value - acc2
        dd = d.reset_index(); tabd = dd[dd.pool.isin(TAB)].groupby('seed').value.mean()
        e['S2_diff_tab'] = M.boot_ci(tabd); e['S2_diff_cifar'] = float(dd[dd.pool == 'cifar'].value.mean()); e['S2_diff_wb'] = float(dd[dd.pool == 'waterbirds'].value.mean())
        e['S2_agree'] = {p: float(q.value.mean()) for p, q in s2[s2.score == v].groupby(np.where(s2[s2.score == v].pool.isin(TAB), 'tabular', s2[s2.score == v].pool))}
        e['copy_cut_tab'] = M.boot_ci(pt3.assign(g=pt3.rankgain_acc - pt3[f'rankgain_sw_{v}']).groupby('seed').g.mean())
        e['copy_cut_cifar'] = float((ct3['rankgain|acc'] - ct3[f'rankgain|dinov2 {v}']).mean()); e['acc_rankgain_cifar'] = float(ct3['rankgain|acc'].mean())
        e['posshare'] = {ds: float(g[f'posshare_{v}'].mean()) for ds, g in cl.groupby('dataset')}
        e['wb_minority_ratio'] = float(dw[f'minority_ratio|dinov2 {v}'].mean())
        e['wb_gain_pooled'] = M.boot_ci(dw[f'gain_pooled|dinov2 {v}']); e['wb_gain_wg'] = M.boot_ci(dw[f'gain_test_wg|dinov2 {v}'])
        e['criteria'] = {
            'C-a': all(T[w]['T4_wins'][v] >= 19 for w in T),
            'C-b': all(T[w]['noise_ratio'][v] <= 1.2 for w in T) and CN[v] <= 1.2,
            'C-c': all(x >= 19 for x in e['S1_wins'].values()),
            'C-d': e['S2_diff_tab'][1] > 0 and e['S2_diff_cifar'] >= -.01 and e['S2_diff_wb'] >= -.01,
            'C-e': e['copy_cut_tab'][0] >= 3.56 and e['copy_cut_cifar'] >= .5 * e['acc_rankgain_cifar'],
            'C-f': all(.8 <= x <= 1.25 for x in e['posshare'].values()) and .8 <= e['wb_minority_ratio'] <= 1.25}
        e['passes_all'] = all(e['criteria'].values())
        S['variants'][v] = e
    ok = [v for v in VARS if S['variants'][v]['passes_all']]
    S['decision'] = max(ok, key=lambda v: S['variants'][v]['S2_diff_tab'][0]) if ok else None
    json.dump(S, open(os.path.join(out, 'h4_summary.json'), 'w'), indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else int(o))
    for v in VARS:
        e = S['variants'][v]
        print(f"\n{v}: criteria {e['criteria']}\n   S1 wins {e['S1_wins']}\n   S2 diff vs accuracy: tabular {e['S2_diff_tab'][0]:+.3f} [{e['S2_diff_tab'][1]:+.3f}, {e['S2_diff_tab'][2]:+.3f}]"
              f"  cifar {e['S2_diff_cifar']:+.3f}  waterbirds {e['S2_diff_wb']:+.3f}\n   noise ratio A {T['A']['noise_ratio'][v]:.2f} B {T['B']['noise_ratio'][v]:.2f} CIFAR {CN[v]:.2f}"
              f"\n   copy cut tab {e['copy_cut_tab'][0]:.2f}  cifar {e['copy_cut_cifar']:.2f} of {e['acc_rankgain_cifar']:.2f}"
              f"\n   class ratio {[round(x, 2) for x in e['posshare'].values()]} wb {e['wb_minority_ratio']:.2f}"
              f"\n   (descriptive) Waterbirds gain pooled {e['wb_gain_pooled'][0]:+.3f}  worst group {e['wb_gain_wg'][0]:+.3f}")
    print('\nDECISION:', S['decision'])


if __name__ == '__main__':
    main(*sys.argv[1:4])
