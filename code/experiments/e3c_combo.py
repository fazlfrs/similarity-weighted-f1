"""E3c — SW together with balanced accuracy, from model-level scores. Protocol: knowledgebase.md section 2.14.
Usage: python3 e3c_combo.py   (reads results/models/*_models.csv, writes results/e3c/)"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sw_metrics as M

OUT = 'results/e3c'; os.makedirs(OUT, exist_ok=True)
SCORES = {'SW 0.4': 'sw_g0.4', 'SW 1.0': 'sw_g1.0', 'balanced': 'bal_id', 'class-aware SW 0.4': 'clssw_g0.4',
          'class-aware SW 1.0': 'clssw_g1.0', 'combined 0.4': 'comb_g0.4', 'SW-balanced 0.4': 'swbal_g0.4', 'SW-balanced 1.0': 'swbal_g1.0'}
SOURCES = [('acs', 'CA_fresh'), ('pubcov', 'fresh_id'), ('employment', 'fresh_id'), ('readmission', 'fresh_id'), ('hypertension', 'fresh_id')]

rows = []                                              # one row per (shifted set, seed)
for src, fresh in SOURCES:
    d = pd.read_csv(f'results/models/{src}_models.csv')
    for (seed, test), g in d.groupby(['seed', 'test']):
        r = dict(source=src, set=test if src == 'acs' else src, seed=seed, is_fresh=test == fresh, family='E3a' if src == 'acs' else 'E3b')
        for lab, col in SCORES.items():
            r[lab] = M.partial_spearman(g[col], g.ood_acc, g.acc_id)
        r['SW 0.4 | acc, bal'] = M.partial_spearman_multi(g['sw_g0.4'], g.ood_acc, [g.acc_id, g.bal_id])
        r['SW 1.0 | acc, bal'] = M.partial_spearman_multi(g['sw_g1.0'], g.ood_acc, [g.acc_id, g.bal_id])
        rows.append(r)
df = pd.DataFrame(rows)
labels = list(SCORES) + ['SW 0.4 | acc, bal', 'SW 1.0 | acc, bal']

# gain over the fresh-ID level, paired by seed
fresh = df[df.is_fresh].set_index(['source', 'seed'])[labels]
sh = df[~df.is_fresh].copy()
gains = sh.apply(lambda r: pd.Series({l: r[l] - fresh.loc[(r.source, r.seed), l] for l in labels}), axis=1)
gains[['source', 'set', 'seed', 'family']] = sh[['source', 'set', 'seed', 'family']]
gains.to_csv(os.path.join(OUT, 'e3c_gains_per_seed.csv'), index=False)

summ = {'per_set': {}, 'across_15_sets': {}, 'pooled': {}}
per_set = gains.groupby('set')[labels].mean()
for s_, g in gains.groupby('set'):
    summ['per_set'][s_] = {l: M.boot_ci(g[l]) for l in labels}
for l in labels:
    summ['across_15_sets'][l] = dict(mean=float(per_set[l].mean()), worst=float(per_set[l].min()), best=float(per_set[l].max()),
                                     n_negative=int((per_set[l] < 0).sum()))
for fam, g in gains.groupby('family'):
    m = g.groupby('seed')[labels].mean()
    summ['pooled'][fam] = {l: M.boot_ci(m[l]) for l in labels}
json.dump(summ, open(os.path.join(OUT, 'e3c_summary.json'), 'w'), indent=1)

# figure: gain per shifted set for four scores
BLUE, ORANGE, AQUA, INK, MUTED, LINE, PURPLE = '#2a78d6', '#eb6834', '#1baf7a', '#15181d', '#6f7782', '#dde1e7', '#6250d6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': LINE, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11, 'axes.titleweight': 'bold'})
order = ['employment', 'hypertension', 'pubcov', 'readmission'] + sorted([s for s in per_set.index if s not in ('employment', 'hypertension', 'pubcov', 'readmission')])
fig, ax = plt.subplots(figsize=(13, 4.6)); x = np.arange(len(order))
for k, (l, c) in enumerate([('SW 0.4', BLUE), ('balanced', ORANGE), ('class-aware SW 0.4', AQUA), ('SW 0.4 | acc, bal', PURPLE)]):
    ax.scatter(x + (k - 1.5) * .17, per_set.loc[order, l], s=34, color=c, label=l if l != 'SW 0.4 | acc, bal' else 'SW 0.4 beyond accuracy AND balanced', zorder=3, edgecolor='white')
ax.axhline(0, color=MUTED, lw=1); ax.axvline(3.5, color=LINE, lw=1)
ax.text(1.5, ax.get_ylim()[1] * .95, 'attribute shifts (E3b)', ha='center', color=MUTED); ax.text(9, ax.get_ylim()[1] * .95, 'ACS states (E3a)', ha='center', color=MUTED)
NICE = {'employment': 'employ-\nment', 'hypertension': 'hyper-\ntension', 'pubcov': 'public\ncoverage', 'readmission': 'readmis-\nsion'}
ax.set_xticks(x, [NICE.get(o_, o_) for o_ in order]); ax.set_ylabel('gain over the no-shift level\n(partial Spearman, mean of 20 seeds)')
ax.set_title('E3c · Each score on all 15 shifted sets', loc='left'); ax.legend(frameon=False, fontsize=8, ncol=4, loc='lower center', bbox_to_anchor=(.5, -.28))
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'e3c_figure.png'), dpi=160)

f = lambda v: f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
for fam in summ['pooled']:
    print(fam, {l: f(v) for l, v in summ['pooled'][fam].items()})
print(pd.DataFrame(summ['across_15_sets']).T.round(3))
