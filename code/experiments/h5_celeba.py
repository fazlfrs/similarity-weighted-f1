"""H5 part B: CelebA, independent test of SW-H (protocol: knowledgebase.md 2.27; written before the data exist).
Inputs (notebook H5_celeba_produce.ipynb): preds.npz (sets pool, test = group-balanced test subset), emb_dinov2.npz, emb_clip.npz.
Usage: python3 h5_celeba.py INDIR OUTDIR"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
import sw_metrics as M
import h3_hardpairs as H3

SEEDS = 20


def unit(E):
    E = np.asarray(E, float); return E / np.linalg.norm(E, axis=1, keepdims=True)


def weights(emb, y):
    out = {}
    for e, X in emb.items():
        Sc, Sh = M.gaussian_sim(X, .2), M.gaussian_sim(X, .4)
        out[f'{e} SW-H'] = M.weights_from_sim(Sc) * (1 + 2.0 * M.importance(Sh, y, 'RB'))
        out[f'{e} plain SW 0.2'] = M.weights_from_sim(Sc)
    return out


def worst_group(P, y, g):
    return np.array([min((p[g == c] == y[g == c]).mean() for c in np.unique(g)) for p in P])


def main(indir, out):
    os.makedirs(out, exist_ok=True)
    z = np.load(os.path.join(indir, 'preds.npz'))
    P, y, g = z['pred_pool'].astype(int), z['y_pool'].astype(int), z['g_pool'].astype(int)
    yt, gt, Pt = z['y_test'].astype(int), z['g_test'].astype(int), z['pred_test'].astype(int)
    targets = {'test': (Pt == yt[None]).mean(1), 'test_wg': worst_group(Pt, yt, gt)}
    emb = {e: unit(np.load(os.path.join(indir, f'emb_{e}.npz'))['pool']) for e in ['dinov2', 'clip']}
    minority = int(pd.Series(y).value_counts().idxmin())
    rows, prow = [], []
    for seed in range(SEEDS):
        idt, fr = train_test_split(np.arange(len(y)), test_size=.5, stratify=g, random_state=seed)
        yi, Pi = y[idt], P[:, idt]
        acc = (Pi == yi).mean(1); fresh = (P[:, fr] == y[fr]).mean(1)
        W = weights({e: X[idt] for e, X in emb.items()}, yi)
        for k, w in W.items():
            sc = np.array([(w * (p == yi)).sum() / w.sum() for p in Pi]); base = M.partial_spearman(sc, fresh, acc)
            r = dict(seed=seed, score=k, minority_ratio=float((w[yi == minority].sum() / w.sum()) / (yi == minority).mean()),
                     tau_acc=M.kendall(acc, sc), neff=M.n_eff(w) / len(w))
            for t, o in targets.items():
                r[f'gain_{t}'] = M.partial_spearman(sc, o, acc) - base
            rows.append(r)
        prow += H3.rows_for('celeba', seed, yi, Pi, {'SW-H': W['dinov2 SW-H'], 'plain SW': W['dinov2 plain SW 0.2']}, 2, np.random.default_rng(10_000 + seed))
        print(f'seed {seed}', flush=True)
    df, dp = pd.DataFrame(rows), pd.DataFrame(prow)
    df.to_csv(os.path.join(out, 'h5_celeba_per_seed.csv'), index=False); dp.to_csv(os.path.join(out, 'h5_celeba_pairs_per_seed.csv'), index=False)
    S = {k: {m: M.boot_ci(q[m]) for m in ['gain_test', 'gain_test_wg', 'minority_ratio', 'tau_acc', 'neff']} for k, q in df.groupby('score')}
    s1 = dp[dp.test == 'S1']; S['S1_wins'] = {k: int((q.value > 0).sum()) for k, q in s1.groupby('score')}
    s2 = dp[(dp.test == 'S2') & (dp.thr == 0.01)].pivot_table(index='seed', columns='score', values='value')
    S['S2'] = dict(swh_minus_acc=M.boot_ci(s2['SW-H'] - s2['accuracy']), agreement={k: float(s2[k].mean()) for k in s2})
    p = S['dinov2 SW-H']
    S['predictions'] = dict(C1_gain_balanced_test=bool(p['gain_test'][1] > 0), C2_gain_worst_group=bool(p['gain_test_wg'][1] > 0),
                            C3_S1=bool(S['S1_wins']['SW-H'] >= 19), C4_neutral=bool(.8 <= p['minority_ratio'][0] <= 1.25),
                            C5_S2=bool(S['S2']['swh_minus_acc'][0] >= -.01))
    json.dump(S, open(os.path.join(out, 'h5_celeba_summary.json'), 'w'), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:3])
