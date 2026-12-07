"""C0: copy-weight ablation (protocol: knowledgebase.md 2.29, fixed before running).
python3 c0_copy_ablation.py -> results/c0_copy"""
import json, os, time, warnings
import pandas as pd
import sw_metrics as M
import e2_redundancy as R
import h5_tabular as T

warnings.filterwarnings('ignore')
DESIGN = ['cancer', 'heart', 'diabetes', 'spambase', 'phoneme', 'magic']
NEW = list(T.SETS)
SEEDS, OUT = 20, 'results/c0_copy'


def main():
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); recs = []
    R.WIDTHS = {'copy': lambda Z, yy: M.weights_from_sim(M.gaussian_sim(Z, .02)), 'plain': lambda Z, yy: M.weights_from_sim(M.gaussian_sim(Z, .4))}
    for ds in DESIGN + NEW:
        X, y = R.load(ds) if ds in DESIGN else T.load(T.SETS[ds])
        for s in range(SEEDS):
            for r in R.run_split(X, y, s):
                r['dataset'] = ds; r['group'] = 'design' if ds in DESIGN else 'new'; recs.append(r)
        print(f'{ds} ({time.time() - t0:.0f}s)', flush=True)
        pd.DataFrame(recs).to_csv(f'{OUT}/c0_per_seed.csv', index=False)
    df = pd.DataFrame(recs); S = {}
    t3 = df[(df.scenario == 'targeted') & (df.copies == 3)].assign(c=lambda q: q.rankgain_acc - q.rankgain_sw_copy, p=lambda q: q.rankgain_acc - q.rankgain_sw_plain,
                                                                     cf=lambda q: q.rankgain_f1 - q.rankgain_swf1_copy)
    for g, q in t3.groupby('group'):
        per = q.groupby('seed')[['c', 'p', 'cf', 'rankgain_acc']].mean()
        S[f'A1_{g}'] = dict(acc_rankgain=M.boot_ci(per.rankgain_acc), cut_copy=M.boot_ci(per.c), cut_plain=M.boot_ci(per.p), cut_copy_f1=M.boot_ci(per.cf),
                            copy_minus_plain=M.boot_ci(per.c - per.p))
    S['A1_per_dataset'] = {ds: dict(acc=float(q.rankgain_acc.mean()), copy=float(q.rankgain_sw_copy.mean()), plain=float(q.rankgain_sw_plain.mean())) for ds, q in t3.groupby('dataset')}
    S['A3'] = {sc: M.boot_ci(df[(df.scenario == sc) & (df.copies == 3)].assign(d=lambda q: q.tau_sw_copy - q.tau_acc).groupby('seed').d.mean()) for sc in ['dense', 'random']}
    cl = df[df.scenario == 'clean']
    S['A4'] = {ds: dict(copy=float(q.tau_acc_vs_sw_copy.mean()), plain=float(q.tau_acc_vs_sw_plain.mean()), posshare_copy=float(q.posshare_copy.mean())) for ds, q in cl.groupby('dataset')}
    S['predictions'] = dict(A1=bool(S['A1_design']['cut_copy'][1] > 0 and S['A1_new']['cut_copy'][1] > 0), A2=bool(S['A1_design']['copy_minus_plain'][1] > 0),
                            A3=bool(all(v[1] > 0 for v in S['A3'].values())), A4=int(sum(v['copy'] > v['plain'] for v in S['A4'].values())))
    S['decision_width_tab'] = 0.02 if (S['predictions']['A1'] and S['predictions']['A3']) else 0.4
    json.dump(S, open(f'{OUT}/c0_summary.json', 'w'), indent=1)
    print(json.dumps(S, indent=1), f'\ntotal {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
