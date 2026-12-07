"""E3e — CIFAR-10 -> CIFAR-10.1 / 10.2. Protocol: knowledgebase.md section 2.16 (+ amendment in 2.17).

Inputs (from the Colab notebook E3e_cifar_produce.ipynb): preds.npz, emb_dinov2.npz, emb_clip.npz.
Per seed (20): disjoint, class-balanced ID test (2000) and fresh-ID set (2000) from the 10k CIFAR-10 test images.
Scores on the ID test: accuracy; SW-accuracy with lambda = 1 (plain), 0.5 (combined, PRIMARY), 0 (class-aware).
Gain = partial rho(score, shifted acc | ID acc) - partial rho(score, fresh-ID acc | ID acc).
Usage: python3 e3e_cifar.py INDIR OUTDIR
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import sw_metrics as M

LAMS = {'plain': 1.0, 'combined': 0.5, 'class-aware': 0.0}
SIMS = [('dinov2', 0.4), ('dinov2', 1.0), ('clip', 0.4), ('clip', 1.0)]   # first = primary
N_ID, SEEDS = 2000, 20


def unit(E):
    E = np.asarray(E, float); return E / np.linalg.norm(E, axis=1, keepdims=True)


def balanced_draw(y, per_class, rng):
    a, b = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0]); a += list(idx[:per_class]); b += list(idx[per_class:2 * per_class])
    return np.array(a), np.array(b)


def main(indir, out):
    os.makedirs(out, exist_ok=True)
    z = np.load(os.path.join(indir, 'preds.npz'))
    names, P, y = z['names'], z['pred_test'].astype(int), z['y_test'].astype(int)
    shifted = {s: (z[f'pred_{s}'].astype(int) == z[f'y_{s}'].astype(int)[None]).mean(1) for s in ['c101', 'c102']}
    emb = {e: unit(np.load(os.path.join(indir, f'emb_{e}.npz'))['test']) for e in ['dinov2', 'clip']}
    rows = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        idt, fr = balanced_draw(y, N_ID // 10, rng)
        yi, Pi = y[idt], P[:, idt]
        acc = (Pi == yi).mean(1); fresh = (P[:, fr] == y[fr]).mean(1)
        for e, m in SIMS:
            S = M.gaussian_sim(emb[e][idt], m)
            for lab, lam in LAMS.items():
                w = M.combined_weights(S, yi, lam)
                sc = np.array([(w * (p == yi)).sum() / w.sum() for p in Pi])
                base = M.partial_spearman(sc, fresh, acc)
                r = dict(seed=seed, sim=f'{e} {m}', score=lab, n_eff=M.n_eff(w), pr_fresh=base)
                for s, o in shifted.items():
                    pr = M.partial_spearman(sc, o, acc); r[f'pr_{s}'] = pr; r[f'gain_{s}'] = pr - base
                    ro, wr = M.who_was_right(sc, acc, o); rf, wf = M.who_was_right(sc, acc, fresh)
                    r[f'right_{s}'] = ro / max(ro + wr, 1); r[f'right_fresh'] = rf / max(rf + wf, 1); r[f'pairs_{s}'] = ro + wr
                    r[f'regret_{s}'] = M.regret(sc, o); r[f'regret_acc_{s}'] = M.regret(acc, o)
                r['gain_pooled'] = (r['gain_c101'] + r['gain_c102']) / 2
                rows.append(r)
        rows.append(dict(seed=seed, sim='-', score='accuracy', **{f'rho_acc_{s}': float(spearmanr(acc, o).correlation) for s, o in shifted.items()}))
        print(f'seed {seed}', flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, 'e3e_per_seed.csv'), index=False)
    summ = {}
    for (sim, lab), q in df[df.sim != '-'].groupby(['sim', 'score'], sort=False):
        summ[f'{sim} | {lab}'] = {k: M.boot_ci(q[k]) for k in ['gain_pooled', 'gain_c101', 'gain_c102', 'pr_c101', 'pr_c102', 'pr_fresh',
                                                              'right_c101', 'right_c102', 'right_fresh', 'regret_c101', 'regret_c102', 'n_eff']}
    acc_rows = df[df.score == 'accuracy']
    summ['accuracy'] = {k: M.boot_ci(acc_rows[k]) for k in ['rho_acc_c101', 'rho_acc_c102']}
    summ['regret_accuracy'] = {s: M.boot_ci(df[df.sim != '-'][f'regret_acc_{s}']) for s in shifted}
    json.dump(summ, open(os.path.join(out, 'e3e_summary.json'), 'w'), indent=1)
    f = lambda v: f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'
    for k, v in summ.items():
        if '|' in k:
            print(f'{k:28s} pooled {f(v["gain_pooled"])}  10.1 {f(v["gain_c101"])}  10.2 {f(v["gain_c102"])}  right {v["right_c101"][0]:.2f}/{v["right_c102"][0]:.2f} (fresh {v["right_fresh"][0]:.2f})  Neff {v["n_eff"][0]:.0f}')
    print('rho(ID acc, shifted acc):', {k: round(v[0], 3) for k, v in summ['accuracy'].items()})


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
