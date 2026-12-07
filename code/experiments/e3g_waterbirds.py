"""E3g — Waterbirds. Protocol: knowledgebase.md section 2.19 (written before the data existed).

Inputs (Colab notebook E3g_waterbirds_produce.ipynb): preds.npz, emb_dinov2.npz, emb_clip.npz with sets pool / val / test.
Per seed (20): the ID pool (2000, training distribution) is split, stratified by group, into ID test (1000) and fresh-ID (1000).
Scores on the ID test: accuracy; SW-accuracy with lambda = 1, 0.5 (PRIMARY), 0; balanced accuracy; F1 and SW-F1 (secondary).
Gain = partial rho(score, target | ID acc) - partial rho(score, fresh-ID acc | ID acc).
Targets: accuracy on val, accuracy on test (pooled = mean of the two); worst-group accuracy on test (secondary).
Usage: python3 e3g_waterbirds.py INDIR OUTDIR
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
import sw_metrics as M

LAMS = {'plain': 1.0, 'combined': 0.5, 'class-aware': 0.0}
SIMS = [('dinov2', 0.4), ('dinov2', 1.0), ('clip', 0.4), ('clip', 1.0)]   # first = primary
SEEDS, PRIMARY = 20, ('dinov2 0.4', 'combined')


def unit(E):
    E = np.asarray(E, float); return E / np.linalg.norm(E, axis=1, keepdims=True)


def worst_group(P, y, g):
    return np.array([min((p[g == c] == y[g == c]).mean() for c in np.unique(g)) for p in P])


def main(indir, out):
    os.makedirs(out, exist_ok=True)
    z = np.load(os.path.join(indir, 'preds.npz'))
    P, y, g = z['pred_pool'].astype(int), z['y_pool'].astype(int), z['g_pool'].astype(int)
    targets = {'val': (z['pred_val'] == z['y_val'][None]).mean(1), 'test': (z['pred_test'] == z['y_test'][None]).mean(1),
               'test_wg': worst_group(z['pred_test'].astype(int), z['y_test'].astype(int), z['g_test'].astype(int))}
    emb = {e: unit(np.load(os.path.join(indir, f'emb_{e}.npz'))['pool']) for e in ['dinov2', 'clip']}
    rows = []
    for seed in range(SEEDS):
        idt, fr = train_test_split(np.arange(len(y)), test_size=.5, stratify=g, random_state=seed)
        yi, Pi = y[idt], P[:, idt]
        acc = (Pi == yi).mean(1); fresh = (P[:, fr] == y[fr]).mean(1)
        f1 = np.array([M.scores(yi, p)['f1'] for p in Pi])
        cand = {('-', 'balanced'): (np.array([M.balanced_acc(yi, p) for p in Pi]), None)}
        for e, m in SIMS:
            S = M.gaussian_sim(emb[e][idt], m)
            for lab, lam in LAMS.items():
                w = M.combined_weights(S, yi, lam)
                cand[(f'{e} {m}', lab)] = (np.array([(w * (p == yi)).sum() / w.sum() for p in Pi]), w)
                if lab == 'combined':
                    cand[(f'{e} {m}', 'combined SW-F1 vs F1')] = (np.array([M.scores(yi, p, w)['f1'] for p in Pi]), w)
        for (sim, lab), (sc, w) in cand.items():
            ctrl = f1 if 'F1' in lab else acc                  # SW-F1 is compared with F1, every other score with accuracy
            base = M.partial_spearman(sc, fresh, ctrl)
            r = dict(seed=seed, sim=sim, score=lab, pr_fresh=base, n_eff_frac=M.n_eff(w) / len(w) if w is not None else np.nan)
            for t, o in targets.items():
                pr = M.partial_spearman(sc, o, ctrl); r[f'pr_{t}'] = pr; r[f'gain_{t}'] = pr - base
                ro, wr = M.who_was_right(sc, ctrl, o); r[f'right_{t}'] = ro / max(ro + wr, 1); r[f'pairs_{t}'] = ro + wr
                r[f'regret_{t}'] = M.regret(sc, o); r[f'regret_acc_{t}'] = M.regret(acc, o)
            rf, wf = M.who_was_right(sc, ctrl, fresh); r['right_fresh'] = rf / max(rf + wf, 1)
            r['gain_pooled'] = (r['gain_val'] + r['gain_test']) / 2
            rows.append(r)
        rows.append(dict(seed=seed, sim='-', score='accuracy', **{f'rho_acc_{t}': float(pd.Series(acc).corr(pd.Series(o), method='spearman')) for t, o in targets.items()}))
        print(f'seed {seed}', flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, 'e3g_per_seed.csv'), index=False)
    keys = ['gain_pooled', 'gain_val', 'gain_test', 'gain_test_wg', 'pr_val', 'pr_test', 'pr_test_wg', 'pr_fresh',
            'right_val', 'right_test', 'right_test_wg', 'right_fresh', 'pairs_test', 'regret_val', 'regret_test', 'regret_test_wg', 'n_eff_frac']
    summ = {}
    for (sim, lab), q in df[df.score != 'accuracy'].groupby(['sim', 'score'], sort=False):
        summ[f'{sim} | {lab}'] = {k: M.boot_ci(q[k]) for k in keys if q[k].notna().any()}
    a = df[df.score == 'accuracy']
    summ['accuracy'] = {k: M.boot_ci(a[k]) for k in ['rho_acc_val', 'rho_acc_test', 'rho_acc_test_wg']}
    summ['regret_accuracy'] = {t: M.boot_ci(df[df.score != 'accuracy'][f'regret_acc_{t}']) for t in targets}
    p = summ[' | '.join(PRIMARY)]
    summ['predictions'] = dict(P1_pooled_gain_gt0=p['gain_pooled'][1] > 0, P2_worst_group_gain_gt0=p['gain_test_wg'][1] > 0,
                               P3_neff_frac_lt_0_9=p['n_eff_frac'][0] < 0.9)
    json.dump(summ, open(os.path.join(out, 'e3g_summary.json'), 'w'), indent=1, default=bool)
    f = lambda v: f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'
    for k, v in summ.items():
        if '|' in k:
            ne = f'  Neff/n {v["n_eff_frac"][0]:.2f}' if 'n_eff_frac' in v else ''
            print(f'{k:40s} pooled {f(v["gain_pooled"])}  val {f(v["gain_val"])}  test {f(v["gain_test"])}  worst-group {f(v["gain_test_wg"])}{ne}')
    print('rho(ID acc, target):', {k: round(v[0], 3) for k, v in summ['accuracy'].items()})
    print('predictions:', summ['predictions'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
