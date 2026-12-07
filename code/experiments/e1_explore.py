"""E1 exploratory follow-up (NOT pre-registered; run after seeing e1 results).
X1  gain over the no-shift level, per width: partial rho(shift) - partial rho(none), from e1_per_seed.csv
X2  redundancy (near-copies of the common class-1 kind, 3x) at several widths, 10 seeds per d
Usage: python3 e1_explore.py OUTDIR   (OUTDIR holds e1_per_seed.csv)
"""
import json, os, sys
import numpy as np, pandas as pd
import sw_metrics as M
import e1_synthetic as E

out = sys.argv[1]
per = pd.read_csv(os.path.join(out, 'e1_per_seed.csv'))
res = {'mults': [float(m) for m in E.MULTS], 'gain_over_null': {}, 'redundancy_by_width': {}}
for d in E.CFG:
    base = per[(per.d == d) & (per['shift'] == 'none')].set_index('seed')
    for s in E.SHIFTS:
        if s == 'none': continue
        q = per[(per.d == d) & (per['shift'] == s)].set_index('seed')
        res['gain_over_null'][f'd{d}_{s}'] = [M.boot_ci(q[f'curve_{j}'] - base[f'curve_{j}']) for j in range(len(E.MULTS))]

WIDTHS = [0.05, 0.1, 0.2, 0.4, 1.0]
for d in E.CFG:
    rows = []
    for seed in range(10):
        w_ = E.World(seed, d); models, T = E.fit_zoo(w_, seed)
        Xid, yid, _, kid = w_.sample(E.N_ID); names = [n for n, _ in models]; pid = {n: f(Xid) for n, f in models}
        idx = np.where((yid == 1) & (kid == int(w_.order[1][0])))[0]; rep = np.repeat(idx, 3)
        rng = np.random.default_rng(seed + 7)
        Xd = np.vstack([Xid, Xid[rep] + rng.normal(0, .02 * w_.std, (len(rep), d))]); yd = np.r_[yid, yid[rep]]
        acc0 = np.array([np.mean(pid[n] == yid) for n in names]); accd = np.array([np.mean(np.r_[pid[n], pid[n][rep]] == yd) for n in names])
        r = dict(seed=seed, tau_acc=M.kendall(acc0, accd))
        for m in WIDTHS:
            w0, wd = M.sw_weights(T(Xid), m), M.sw_weights(T(Xd), m)
            s0 = np.array([M.scores(yid, pid[n], w0)['acc'] for n in names]); sd = np.array([M.scores(yd, np.r_[pid[n], pid[n][rep]], wd)['acc'] for n in names])
            r[f'tau_sw_{m}'] = M.kendall(s0, sd); r[f'chg_sw_{m}'] = float(np.mean(np.abs(sd - s0)))
            r[f'cluster_share_{m}'] = float(wd[np.r_[idx, np.arange(len(yid), len(yd))]].sum() / wd.sum()); r[f'cluster_share0_{m}'] = float(w0[idx].sum() / w0.sum())
        r['chg_acc'] = float(np.mean(np.abs(accd - acc0)))
        rows.append(r); print(f'd={d} seed={seed}', flush=True)
    q = pd.DataFrame(rows)
    res['redundancy_by_width'][f'd{d}'] = dict(tau_acc=M.boot_ci(q.tau_acc), chg_acc=M.boot_ci(q.chg_acc),
        **{f'm{m}': dict(tau_sw=M.boot_ci(q[f'tau_sw_{m}']), chg_sw=M.boot_ci(q[f'chg_sw_{m}']),
                         share_before=float(q[f'cluster_share0_{m}'].mean()), share_after=float(q[f'cluster_share_{m}'].mean())) for m in WIDTHS})
json.dump(res, open(os.path.join(out, 'e1_explore.json'), 'w'), indent=1)
