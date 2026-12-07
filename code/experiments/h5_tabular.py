"""H5 part A: independent test of the final SW-H on four new tabular sets (protocol: knowledgebase.md 2.27, fixed before running).
python3 h5_tabular.py -> results/h5_tab"""
import json, os, time, warnings
import numpy as np, pandas as pd
from sklearn.datasets import fetch_openml
import sw_metrics as M
import e2_redundancy as R
import h3_hardpairs as H3

warnings.filterwarnings('ignore')
SETS = {'qsar-biodeg': 1494, 'kc1': 1067, 'ozone-level-8hr': 1487, 'blood-transfusion': 1464}
SEEDS, OUT = 20, 'results/h5_tab'


def swh(Z, y):
    Sc, Sh = M.gaussian_sim(Z, .02), M.gaussian_sim(Z, .4)
    return M.weights_from_sim(Sc) * (1 + 2.0 * M.importance(Sh, y, 'RB')), M.weights_from_sim(Sc)


def load(i):
    b = fetch_openml(data_id=i, as_frame=True, data_home=R.DATA, parser='auto')
    X = b.data.apply(pd.to_numeric, errors='coerce').to_numpy(float); t = pd.Series(b.target).astype(str)
    return X, (t == t.value_counts().index[-1]).astype(int).to_numpy()      # minority class = positive


def main():
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    R.WIDTHS = {'plain': lambda Z, yy: M.weights_from_sim(M.gaussian_sim(Z, .4)), 'swh': lambda Z, yy: swh(Z, yy)[0]}
    cop, pairs, noise = [], [], []
    for ds, i in SETS.items():
        X, y = load(i)
        print(f'{ds}: n={len(y)} d={X.shape[1]} pos={y.mean():.2f}', flush=True)
        for s in range(SEEDS):
            for r in R.run_split(X, y, s):
                r['dataset'] = ds; cop.append(r)
            Z, yt, P = H3.tab_clean(X, y, s)
            v, _ = swh(Z, yt)
            pairs += H3.rows_for(ds, s, yt, P, {'SW-H': v, 'plain SW': M.weights_from_sim(M.gaussian_sim(Z, .4))}, 2, np.random.default_rng(10_000 + s))
            r = np.random.default_rng(20_000 + s); flip = r.choice(len(yt), int(round(.05 * len(yt))), replace=False)
            yn = yt.copy(); yn[flip] ^= 1; vn, wc = swh(Z, yn)
            noise.append(dict(dataset=ds, seed=s, ratio=float((vn[flip].sum() / vn.sum()) / (wc[flip].sum() / wc.sum()))))
        print(f'  done ({time.time() - t0:.0f}s)', flush=True)
    dc, dp, dn = pd.DataFrame(cop), pd.DataFrame(pairs), pd.DataFrame(noise)
    dc.to_csv(f'{OUT}/h5_copies_per_seed.csv', index=False); dp.to_csv(f'{OUT}/h5_pairs_per_seed.csv', index=False); dn.to_csv(f'{OUT}/h5_noise_per_seed.csv', index=False)

    S = {}
    t3 = dc[(dc.scenario == 'targeted') & (dc.copies == 3)]
    per = t3.assign(c=t3.rankgain_acc - t3.rankgain_sw_swh, p=t3.rankgain_acc - t3.rankgain_sw_plain).groupby('seed')[['c', 'p']].mean()
    S['I1'] = dict(acc_rankgain=M.boot_ci(t3.groupby('seed').rankgain_acc.mean()), cut_swh=M.boot_ci(per.c), cut_plain=M.boot_ci(per.p),
                   swh_minus_plain=M.boot_ci(per.c - per.p), per_dataset={ds: float((g.rankgain_acc - g.rankgain_sw_swh).mean()) for ds, g in t3.groupby('dataset')})
    S['I2'] = {sc: M.boot_ci(dc[(dc.scenario == sc) & (dc.copies == 3)].assign(d=lambda q: q.tau_sw_swh - q.tau_acc).groupby('seed').d.mean()) for sc in ['dense', 'random']}
    cl = dc[dc.scenario == 'clean']
    S['I3'] = {ds: float(g.posshare_swh.mean()) for ds, g in cl.groupby('dataset')}
    S['I3_plain'] = {ds: float(g.posshare_plain.mean()) for ds, g in cl.groupby('dataset')}
    s1 = dp[dp.test == 'S1']
    S['I4'] = {ds: int((g[g.score == 'SW-H'].value > 0).sum()) for ds, g in s1.groupby('pool')}
    S['I4_plain'] = {ds: int((g[g.score == 'plain SW'].value > 0).sum()) for ds, g in s1.groupby('pool')}
    s2 = dp[(dp.test == 'S2') & (dp.thr == 0.01)].pivot_table(index=['pool', 'seed'], columns='score', values='value').reset_index()
    d = s2.assign(d=s2['SW-H'] - s2['accuracy'], dpl=s2['plain SW'] - s2['accuracy'])
    S['I5'] = dict(swh_minus_acc=M.boot_ci(d.groupby('seed').d.mean()), plain_minus_acc=M.boot_ci(d.groupby('seed').dpl.mean()),
                   per_dataset={ds: float(g.d.mean()) for ds, g in d.groupby('pool')},
                   agreement={k: float(s2[k].mean()) for k in ['SW-H', 'accuracy', 'plain SW', 'balanced accuracy']})
    S['I6'] = {ds: float(g.ratio.mean()) for ds, g in dn.groupby('dataset')}
    S['predictions'] = dict(
        I1=bool(S['I1']['cut_swh'][1] > 0 and S['I1']['swh_minus_plain'][1] > 0),
        I2=bool(all(v[1] > 0 for v in S['I2'].values())),
        I3=bool(all(.8 <= v <= 1.25 for v in S['I3'].values())),
        I4=bool(all(v >= 19 for v in S['I4'].values())),
        I5=bool(S['I5']['swh_minus_acc'][1] > 0),
        I6=bool(all(v <= 1.2 for v in S['I6'].values())))
    json.dump(S, open(f'{OUT}/h5_tab_summary.json', 'w'), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main()
