"""E2c — near-copies in an image test set (CIFAR-10). Protocol: knowledgebase.md section 2.20 (written before the data existed).

Inputs (Colab notebook E2c_image_copies_produce.ipynb): preds.npz, emb_dinov2.npz, emb_clip.npz with sets pool, aug1, aug2, aug3.
Per seed (20): ID test = 2000 random pool images; a 20% subset (dense / random / targeted) is padded with 1 or 3 of its augmented copies,
using the models' own predictions and the encoders' own embeddings of each copy.
Usage: python3 e2c_image_copies.py INDIR OUTDIR
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
import sw_metrics as M

N_ID, FRAC, SEEDS = 2000, 0.20, 20
LAMS = {'plain': 1.0, 'combined': 0.5, 'class-aware': 0.0}
SIMS = [('dinov2', 0.4), ('dinov2', 0.2), ('clip', 0.4), ('clip', 0.2)]


def unit(E):
    E = np.asarray(E, float); return E / np.linalg.norm(E, axis=1, keepdims=True)


def ranks_desc(v):
    return rankdata(-np.asarray(v), method='average')


def all_scores(emb, y, P):
    out = {'acc': (P == y).mean(1)}
    for e, m in SIMS:
        S = M.gaussian_sim(emb[e], m)
        for lab, lam in LAMS.items():
            w = M.combined_weights(S, y, lam)
            out[f'{e} {m} | {lab}'] = np.array([(w * (p == y)).sum() / w.sum() for p in P])
    return out


def main(indir, out):
    os.makedirs(out, exist_ok=True)
    z = np.load(os.path.join(indir, 'preds.npz'))
    y = z['y_pool'].astype(int); P = {k: z[f'pred_{k}'].astype(int) for k in ['pool', 'aug1', 'aug2', 'aug3']}
    E = {e: {k: unit(v) for k, v in np.load(os.path.join(indir, f'emb_{e}.npz')).items()} for e in ['dinov2', 'clip']}
    # premise P4: image-to-copy distance vs distance to the nearest other pool image (DINOv2; on a random 2000 for the NN)
    prem = {}
    for e in E:
        d_copy = np.linalg.norm(E[e]['pool'] - E[e]['aug1'], axis=1)
        s = np.random.default_rng(0).choice(len(y), 2000, replace=False); D2 = M.sq_dists(E[e]['pool'][s]); np.fill_diagonal(D2, np.inf)
        prem[e] = dict(median_copy_dist=float(np.median(d_copy)), median_nn_dist=float(np.median(np.sqrt(D2.min(1)))),
                       copy_pred_agreement=float(np.mean(P['pool'] == P['aug1'])))
    rows = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        idt = rng.choice(len(y), N_ID, replace=False); yi = y[idt]; Pi = P['pool'][:, idt]
        emb = {e: E[e]['pool'][idt] for e in E}
        clean = all_scores(emb, yi, Pi); acc = clean['acc']
        order = np.argsort(acc); mid = order[len(order) // 3: 2 * len(order) // 3]; target = int(rng.choice(mid))
        D2 = M.sq_dists(emb['dinov2']); dens = 1 / np.sqrt(np.sort(D2, 1)[:, 1:11].mean(1) + 1e-12)
        m = int(round(FRAC * N_ID))
        right = np.where(Pi[target] == yi)[0]
        subsets = {'dense': np.argsort(-dens)[:m], 'random': rng.choice(N_ID, m, replace=False),
                   'targeted': rng.choice(right, min(m, len(right)), replace=False)}
        for sc, S in subsets.items():
            for c in [1, 3]:
                augs = [f'aug{k}' for k in range(1, c + 1)]
                src = idt[S]
                yp = np.r_[yi, np.tile(y[src], c)]
                Pp = np.hstack([Pi] + [P[a][:, src] for a in augs])
                embp = {e: np.vstack([emb[e]] + [E[e][a][src] for a in augs]) for e in E}
                pad = all_scores(embp, yp, Pp)
                r = dict(seed=seed, scenario=sc, copies=c, added=len(src) * c)
                for k in clean:
                    r[f'tau|{k}'] = M.kendall(clean[k], pad[k])
                    r[f'rankgain|{k}'] = float(ranks_desc(clean[k])[target] - ranks_desc(pad[k])[target])
                rows.append(r)
        print(f'seed {seed}', flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, 'e2c_per_seed.csv'), index=False)
    keys = [k[4:] for k in df.columns if k.startswith('tau|') and k != 'tau|acc']
    summ = {'premise': prem}
    for (sc, c), q in df.groupby(['scenario', 'copies']):
        e = {'acc': dict(tau=M.boot_ci(q['tau|acc']), rankgain=M.boot_ci(q['rankgain|acc']))}
        for k in keys:
            e[k] = dict(tau=M.boot_ci(q[f'tau|{k}']), rankgain=M.boot_ci(q[f'rankgain|{k}']),
                        diff_tau=M.boot_ci(q[f'tau|{k}'] - q['tau|acc']), cut_rankgain=M.boot_ci(q['rankgain|acc'] - q[f'rankgain|{k}']))
        summ[f'{sc}_x{c}'] = e
    t3 = summ['targeted_x3']; P1k, P2k = 'dinov2 0.4 | combined', 'dinov2 0.2 | combined'
    summ['predictions'] = dict(
        P1_paper_rule_cut_gt0=t3[P1k]['cut_rankgain'][1] > 0,
        P2_sigma02_cut_gt0_and_half=(t3[P2k]['cut_rankgain'][1] > 0) and (t3[P2k]['cut_rankgain'][0] >= .5 * t3['acc']['rankgain'][0]),
        P3_sigma02_tau_dense_random=all(summ[f'{s}_x3'][P2k]['diff_tau'][1] > 0 for s in ['dense', 'random']),
        P4_copy_closer_than_nn=prem['dinov2']['median_copy_dist'] < prem['dinov2']['median_nn_dist'])
    json.dump(summ, open(os.path.join(out, 'e2c_summary.json'), 'w'), indent=1, default=bool)
    f = lambda v: f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
    print('premise:', prem)
    for sc in ['targeted_x3', 'targeted_x1', 'dense_x3', 'random_x3']:
        print(f'\n{sc}: accuracy rank gain {f(summ[sc]["acc"]["rankgain"])}')
        for k in keys:
            print(f'  {k:28s} rank-gain cut {f(summ[sc][k]["cut_rankgain"])}   tau gain {f(summ[sc][k]["diff_tau"])}')
    print('\npredictions:', summ['predictions'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
