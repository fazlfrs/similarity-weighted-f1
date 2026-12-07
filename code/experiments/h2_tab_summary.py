"""H2 tabular analysis (protocol: knowledgebase.md 2.24): R1, R1b, R3a, R4, reproduction check against results/e2b.
python3 h2_tab_summary.py -> results/h2_tab/h2_tab_summary.json"""
import json, numpy as np, pandas as pd
import sw_metrics as M

new = pd.read_csv('results/h2_tab/e2_per_seed.csv')
old = pd.read_csv('results/e2b/e2_per_seed.csv')
keycols = ['dataset', 'seed', 'scenario', 'copies']
common = [c for c in old.columns if c in new.columns and c not in keycols and old[c].dtype != object]
mg = old.merge(new, on=keycols, suffixes=('_o', '_n'))
maxdiff = max(float(np.nanmax(np.abs(mg[f'{c}_o'] - mg[f'{c}_n']))) if mg[f'{c}_o'].notna().any() else 0.0 for c in common)

S = {'reproduction_max_abs_diff_vs_e2b': maxdiff, 'n_common_columns': len(common)}
W = ['g0.4', 'swh', 'swhlin', 'hardonly', 'comb0.5']
pad = new[new.scenario != 'clean']
for (sc, c), q in pad.groupby(['scenario', 'copies']):
    e = {'acc_rankgain': M.boot_ci(q.groupby('seed')['rankgain_acc'].mean())}
    for w in W:
        per = q.assign(g=q['rankgain_acc'] - q[f'rankgain_sw_{w}'], d=q[f'tau_sw_{w}'] - q['tau_acc']).groupby('seed')[['g', 'd']].mean()
        e[w] = dict(cut=M.boot_ci(per.g), diff_tau=M.boot_ci(per.d),
                    per_dataset_cut={ds: float((g['rankgain_acc'] - g[f'rankgain_sw_{w}']).mean()) for ds, g in q.groupby('dataset')})
    S[f'pooled_{sc}_x{c}'] = e
cl = new[new.scenario == 'clean']
S['clean'] = {}
for w in W:
    per = cl.assign(d=cl[f'shortrank_sw_{w}'] - cl['shortrank_acc']).groupby('seed')['d'].mean()
    S['clean'][w] = dict(shortrank_diff_pooled=M.boot_ci(per),
                         shortrank_diff_per_dataset={ds: float((g[f'shortrank_sw_{w}'] - g['shortrank_acc']).mean()) for ds, g in cl.groupby('dataset')},
                         posshare_ratio={ds: float(g[f'posshare_{w}'].mean()) for ds, g in cl.groupby('dataset')},
                         tau_acc={ds: float(g[f'tau_acc_vs_sw_{w}'].mean()) for ds, g in cl.groupby('dataset')})
t3 = S['pooled_targeted_x3']['swh']
S['predictions'] = dict(
    R1_cut_gt0_and_ge_3_56=bool(t3['cut'][1] > 0 and t3['cut'][0] >= 3.56),
    R1b_tau_dense_random=bool(all(S[f'pooled_{s}_x3']['swh']['diff_tau'][1] > 0 for s in ['dense', 'random'])),
    R3a_shortcut_worse=bool(S['clean']['swh']['shortrank_diff_pooled'][1] > 0),
    R4_posshare_all_within=bool(all(.8 <= v <= 1.25 for v in S['clean']['swh']['posshare_ratio'].values())))
json.dump(S, open('results/h2_tab/h2_tab_summary.json', 'w'), indent=1)
f = lambda v: f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
print(f'reproduction vs E2b: max |diff| {maxdiff:.2e} over {len(common)} columns')
print('targeted x3: accuracy rank gain', f(S['pooled_targeted_x3']['acc_rankgain']))
for w in W:
    print(f'  {w:9s} cut x3 {f(S["pooled_targeted_x3"][w]["cut"])}  x1 {f(S["pooled_targeted_x1"][w]["cut"])}  tau dense {f(S["pooled_dense_x3"][w]["diff_tau"])}  random {f(S["pooled_random_x3"][w]["diff_tau"])}')
    print(f'            per dataset cut x3', {k: round(v, 1) for k, v in S['pooled_targeted_x3'][w]['per_dataset_cut'].items()})
    print(f'            shortcut rank diff {f(S["clean"][w]["shortrank_diff_pooled"])}', {k: round(v, 1) for k, v in S['clean'][w]['shortrank_diff_per_dataset'].items()})
    print(f'            positive share ratio', {k: round(v, 2) for k, v in S['clean'][w]['posshare_ratio'].items()}, ' tau(acc)', {k: round(v, 2) for k, v in S['clean'][w]['tau_acc'].items()})
print('predictions:', S['predictions'])
