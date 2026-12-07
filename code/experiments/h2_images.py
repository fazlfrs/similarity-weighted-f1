"""H2 on images (protocol: knowledgebase.md 2.24, fixed before running).
A. CIFAR-10 copies (E2c data, same seeds and draws as e2c_image_copies.py): R2, R2b, R3b.
B. Waterbirds (E3g data, same splits as e3g_waterbirds.py): R3c, R4, R5, descriptive shift gains.
Usage: python3 h2_images.py E2C_DATA_DIR E3G_DATA_DIR OUTDIR"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split
import sw_metrics as M

N_ID, FRAC, SEEDS, BETA = 2000, 0.20, 20, 2.0
COPY_W, HARD_W = 0.2, 0.4


def unit(E):
    E = np.asarray(E, float); return E / np.linalg.norm(E, axis=1, keepdims=True)


def ranks_desc(v):
    return rankdata(-np.asarray(v), method='average')


def weight_set(emb, y):
    """All weights compared in H2 (images)."""
    out = {}
    for e in emb:
        Sc, Sh = M.gaussian_sim(emb[e], COPY_W), M.gaussian_sim(emb[e], HARD_W)
        out[f'{e} SW-H'] = M.two_kernel_weights(Sc, Sh, y, BETA, 'boundary')
        out[f'{e} SW-H linear'] = M.two_kernel_weights(Sc, Sh, y, BETA, 'linear')
        h = M.hardness(Sh, y); out[f'{e} hardness only'] = 1 + BETA * 2 * np.minimum(h, 1 - h)
        out[f'{e} plain SW 0.2'] = M.weights_from_sim(Sc)
    return out


def wacc(P, y, w):
    return np.array([(w * (p == y)).sum() / w.sum() for p in P])


def part_cifar(indir):
    z = np.load(os.path.join(indir, 'preds.npz')); names = list(json.load(open(os.path.join(indir, 'meta.json')))['accuracy'])
    y = z['y_pool'].astype(int); P = {k: z[f'pred_{k}'].astype(int) for k in ['pool', 'aug1', 'aug2', 'aug3']}
    E = {e: {k: unit(v) for k, v in np.load(os.path.join(indir, f'emb_{e}.npz')).items()} for e in ['dinov2', 'clip']}
    short = [i for i, n in enumerate(names) if n.startswith('pixels') or n.startswith('colourhist')]
    rows = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)                       # same draw order as e2c_image_copies.py
        idt = rng.choice(len(y), N_ID, replace=False); yi = y[idt]; Pi = P['pool'][:, idt]
        emb = {e: E[e]['pool'][idt] for e in E}
        W = weight_set(emb, yi); acc = (Pi == yi).mean(1)
        clean = {'acc': acc, **{k: wacc(Pi, yi, w) for k, w in W.items()}}
        cl = dict(seed=seed, part='cifar', scenario='clean')
        for k, v in clean.items():
            cl[f'shortrank|{k}'] = float(ranks_desc(v)[short].mean())
            if k != 'acc':
                cl[f'tau_acc|{k}'] = M.kendall(acc, v); cl[f'neff|{k}'] = M.n_eff(W[k]) / N_ID
        rows.append(cl)
        order = np.argsort(acc); mid = order[len(order) // 3: 2 * len(order) // 3]; target = int(rng.choice(mid))
        D2 = M.sq_dists(emb['dinov2']); dens = 1 / np.sqrt(np.sort(D2, 1)[:, 1:11].mean(1) + 1e-12)
        m = int(round(FRAC * N_ID)); right = np.where(Pi[target] == yi)[0]
        subsets = {'dense': np.argsort(-dens)[:m], 'random': rng.choice(N_ID, m, replace=False),
                   'targeted': rng.choice(right, min(m, len(right)), replace=False)}
        for sc, S in subsets.items():
            for c in [1, 3]:
                augs = [f'aug{k}' for k in range(1, c + 1)]; src = idt[S]
                yp = np.r_[yi, np.tile(y[src], c)]; Pp = np.hstack([Pi] + [P[a][:, src] for a in augs])
                embp = {e: np.vstack([emb[e]] + [E[e][a][src] for a in augs]) for e in E}
                Wp = weight_set(embp, yp)
                pad = {'acc': (Pp == yp).mean(1), **{k: wacc(Pp, yp, w) for k, w in Wp.items()}}
                r = dict(seed=seed, part='cifar', scenario=sc, copies=c)
                for k in clean:
                    r[f'tau|{k}'] = M.kendall(clean[k], pad[k])
                    r[f'rankgain|{k}'] = float(ranks_desc(clean[k])[target] - ranks_desc(pad[k])[target])
                rows.append(r)
        print(f'cifar seed {seed}', flush=True)
    return pd.DataFrame(rows), [names[i] for i in short]


def worst_group(P, y, g):
    return np.array([min((p[g == c] == y[g == c]).mean() for c in np.unique(g)) for p in P])


def part_waterbirds(indir):
    z = np.load(os.path.join(indir, 'preds.npz')); names = list(json.load(open(os.path.join(indir, 'meta.json')))['accuracy'])
    P, y, g = z['pred_pool'].astype(int), z['y_pool'].astype(int), z['g_pool'].astype(int)
    targets = {'val': (z['pred_val'] == z['y_val'][None]).mean(1), 'test': (z['pred_test'] == z['y_test'][None]).mean(1),
               'test_wg': worst_group(z['pred_test'].astype(int), z['y_test'].astype(int), z['g_test'].astype(int))}
    E = {e: unit(np.load(os.path.join(indir, f'emb_{e}.npz'))['pool']) for e in ['dinov2', 'clip']}
    short = [i for i, n in enumerate(names) if n.startswith('pixels') or 'colourhist' in n]
    gshare = pd.Series(g).value_counts(normalize=True); rare = gshare[gshare < .10].index.to_numpy()
    minority = int(pd.Series(y).value_counts().idxmin())
    rows = []
    for seed in range(SEEDS):
        idt, fr = train_test_split(np.arange(len(y)), test_size=.5, stratify=g, random_state=seed)   # as e3g_waterbirds.py
        yi, Pi, gi = y[idt], P[:, idt], g[idt]
        acc = (Pi == yi).mean(1); fresh = (P[:, fr] == y[fr]).mean(1)
        W = weight_set({e: E[e][idt] for e in E}, yi)
        scores = {'acc': acc, **{k: wacc(Pi, yi, w) for k, w in W.items()}}
        r = dict(seed=seed, part='waterbirds', scenario='clean', rare_count_share=float(np.isin(gi, rare).mean()),
                 minority_count_share=float((yi == minority).mean()))
        for k, v in scores.items():
            r[f'shortrank|{k}'] = float(ranks_desc(v)[short].mean())
            if k == 'acc':
                continue
            w = W[k]
            r[f'rare_share|{k}'] = float(w[np.isin(gi, rare)].sum() / w.sum())
            r[f'minority_ratio|{k}'] = float((w[yi == minority].sum() / w.sum()) / (yi == minority).mean())
            r[f'tau_acc|{k}'] = M.kendall(acc, v); r[f'neff|{k}'] = M.n_eff(w) / len(w)
            base = M.partial_spearman(v, fresh, acc)
            for t, o in targets.items():
                r[f'gain_{t}|{k}'] = M.partial_spearman(v, o, acc) - base
            r[f'gain_pooled|{k}'] = (r[f'gain_val|{k}'] + r[f'gain_test|{k}']) / 2
        rows.append(r)
        print(f'waterbirds seed {seed}', flush=True)
    return pd.DataFrame(rows), [names[i] for i in short], [int(x) for x in rare]


def main(cdir, wdir, out):
    os.makedirs(out, exist_ok=True)
    fc, fw = os.path.join(out, 'h2_cifar_per_seed.csv'), os.path.join(out, 'h2_waterbirds_per_seed.csv')
    if os.environ.get('H2_FROM_CSV') and os.path.exists(fc) and os.path.exists(fw):        # summary only, from saved per-seed rows
        dc, dw = pd.read_csv(fc), pd.read_csv(fw)
        meta = json.load(open(os.path.join(out, 'h2_meta.json'))); short_c, short_w, rare = meta['short_c'], meta['short_w'], meta['rare']
    else:
        dc, short_c = part_cifar(cdir); dw, short_w, rare = part_waterbirds(wdir)
        dc.to_csv(fc, index=False); dw.to_csv(fw, index=False)
        json.dump(dict(short_c=short_c, short_w=short_w, rare=rare), open(os.path.join(out, 'h2_meta.json'), 'w'))
    keys = [c.split('|', 1)[1] for c in dc.columns if c.startswith('tau|') and c != 'tau|acc']
    S = dict(shortcut_models=dict(cifar=short_c, waterbirds=short_w), rare_groups=rare, cifar={}, waterbirds={})
    cl = dc[dc.scenario == 'clean']
    for k in keys:
        S['cifar'][k] = dict(shortrank_diff=M.boot_ci(cl[f'shortrank|{k}'] - cl['shortrank|acc']), tau_acc=M.boot_ci(cl[f'tau_acc|{k}']),
                             neff=M.boot_ci(cl[f'neff|{k}']))
        for (sc, c), q in dc[dc.scenario != 'clean'].groupby(['scenario', 'copies']):
            S['cifar'][k][f'{sc}_x{int(c)}'] = dict(cut=M.boot_ci(q['rankgain|acc'] - q[f'rankgain|{k}']), diff_tau=M.boot_ci(q[f'tau|{k}'] - q['tau|acc']))
    for (sc, c), q in dc[dc.scenario != 'clean'].groupby(['scenario', 'copies']):
        S['cifar'][f'acc_rankgain_{sc}_x{int(c)}'] = M.boot_ci(q['rankgain|acc'])
    for k in keys:
        S['waterbirds'][k] = {m: M.boot_ci(dw[f'{m}|{k}'] if m != 'shortrank_diff' else dw[f'shortrank|{k}'] - dw['shortrank|acc'])
                              for m in ['shortrank_diff', 'rare_share', 'minority_ratio', 'tau_acc', 'neff', 'gain_pooled', 'gain_test_wg']}
    S['waterbirds']['rare_count_share'] = M.boot_ci(dw['rare_count_share'])
    p, t3 = 'dinov2 SW-H', S['cifar']['dinov2 SW-H']['targeted_x3']
    S['predictions'] = dict(
        R2_cut_gt0_and_half=bool(t3['cut'][1] > 0 and t3['cut'][0] >= .5 * S['cifar']['acc_rankgain_targeted_x3'][0]),
        R2b_tau_dense_random=bool(all(S['cifar'][p][f'{s}_x3']['diff_tau'][1] > 0 for s in ['dense', 'random'])),
        R3b_cifar_shortcut_worse=bool(S['cifar'][p]['shortrank_diff'][1] > 0),
        R3c_waterbirds_shortcut_worse=bool(S['waterbirds'][p]['shortrank_diff'][1] > 0),
        R4_waterbirds_minority_ratio=bool(.8 <= S['waterbirds'][p]['minority_ratio'][0] <= 1.25),
        R5_rare_share_1_5x=bool(S['waterbirds'][p]['rare_share'][0] >= 1.5 * S['waterbirds']['rare_count_share'][0]))
    json.dump(S, open(os.path.join(out, 'h2_images_summary.json'), 'w'), indent=1)
    f = lambda v: f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'
    print('\nCIFAR: accuracy rank gain targeted x3', f(S['cifar']['acc_rankgain_targeted_x3']))
    for k in keys:
        c = S['cifar'][k]
        print(f'  {k:24s} cut x3 {f(c["targeted_x3"]["cut"])}  tau dense {f(c["dense_x3"]["diff_tau"])}  random {f(c["random_x3"]["diff_tau"])}  shortcut rank diff {f(c["shortrank_diff"])}  tau(acc) {c["tau_acc"][0]:.2f}')
    print('Waterbirds: rare count share', f(S['waterbirds']['rare_count_share']))
    for k in keys:
        c = S['waterbirds'][k]
        print(f'  {k:24s} rare share {f(c["rare_share"])}  minority ratio {c["minority_ratio"][0]:.2f}  shortcut rank diff {f(c["shortrank_diff"])}  gain pooled {f(c["gain_pooled"])}  worst group {f(c["gain_test_wg"])}')
    print('predictions:', S['predictions'])


if __name__ == '__main__':
    main(*sys.argv[1:4])
