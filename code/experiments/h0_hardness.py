"""H0 toy checks for hardness weighting (protocol: knowledgebase.md 2.22, fixed before running).
python3 h0_hardness.py -> results/h0/h0_summary.json and printed PASS/FAIL lines."""
import os, json, numpy as np
import sw_metrics as M

BETA, MULT, SEEDS = 2.0, 0.4, 20
out, lines = {}, []


def report(name, ok, msg):
    lines.append(f"{'PASS' if ok else 'FAIL'} {name}: {msg}"); print(lines[-1])


def world(rng, n0, n1):
    """Two overlapping 2-D Gaussians, means (-1,0) and (+1,0), unit variance."""
    X = np.vstack([rng.normal([-1, 0], 1, (n0, 2)), rng.normal([1, 0], 1, (n1, 2))])
    y = np.r_[np.zeros(n0, int), np.ones(n1, int)]
    return X, y


def bayes_hard(X):
    """True Bayes hardness min(p, 1-p) with equal priors: log-odds = 2 x1."""
    p = 1 / (1 + np.exp(-2 * X[:, 0]))
    return np.minimum(p, 1 - p)


# ---------------------------------------------------------------- T1-T3 on one world
rng = np.random.default_rng(0)
X, y = world(rng, 500, 500)
S = M.gaussian_sim(X, MULT)
pred = np.where(rng.random(len(y)) < .8, y, 1 - y)
w = M.weights_from_sim(S)
report('T1 beta=0 equals plain SW', np.allclose(M.hardness_weights(S, y, 0.0), w), 'max diff %.1e' % np.abs(M.hardness_weights(S, y, 0.0) - w).max())
v = M.hardness_weights(S, y, BETA)
a1, a0, ar = M.scores(y, y, v)['acc'], M.scores(y, 1 - y, v)['acc'], M.scores(y, pred, v)
report('T2 bounds', a1 == 1 and a0 == 0 and all(0 <= ar[k] <= 1 for k in ar), f'all right {a1}, all wrong {a0}, random acc {ar["acc"]:.3f} f1 {ar["f1"]:.3f}')
h = M.hardness(S, y); g = 1 + BETA * h; c = (pred == y).astype(float); e = 1 - h
cp = ((w * g * (c - e)).sum() + (w * g * e).sum()) / (w * g).sum()
report('T3 credit/penalty identity', np.isclose(cp, ar['acc']), f'{cp:.6f} vs {ar["acc"]:.6f}')

# ---------------------------------------------------------------- T4 separation, independent hardness
gaps = {b: [] for b in (0.0, 1.0, 2.0, 4.0)}; wins = 0; trad = []
for s in range(SEEDS):
    r = np.random.default_rng(100 + s)
    X, y = world(r, 500, 500); S = M.gaussian_sim(X, MULT); bh = bayes_hard(X)
    order = np.argsort(bh)
    pE = y.copy(); pE[order[-100:]] ^= 1                              # wrong on the 100 hardest
    pH = y.copy(); pH[r.choice(order[:500], 100, replace=False)] ^= 1  # wrong on 100 of the easiest half
    trad.append(M.scores(y, pH)['acc'] - M.scores(y, pE)['acc'])
    for b in gaps:
        vb = M.hardness_weights(S, y, b)
        gaps[b].append(M.scores(y, pH, vb)['acc'] - M.scores(y, pE, vb)['acc'])
    wins += gaps[BETA][-1] > 0
out['T4'] = {str(b): M.boot_ci(np.array(gaps[b])) for b in gaps}; out['T4']['trad_gap_max'] = float(np.abs(trad).max())
out['T4']['corr_h_bayes'] = float(np.corrcoef(M.hardness(S, y), bh)[0, 1])
report('T4 hard-right model above easy-right model', wins >= 19,
       f'{wins}/20 seeds at beta=2; gap H-E: ' + ', '.join(f'beta {b:g} {np.mean(gaps[b]):+.3f}' for b in gaps)
       + f'; plain accuracy gap {np.abs(trad).max():.3f}; corr(h, Bayes hardness) {out["T4"]["corr_h_bayes"]:.2f}')

# ---------------------------------------------------------------- T5 class size
rc, ru = [], []
for s in range(SEEDS):
    r = np.random.default_rng(200 + s)
    X, y = world(r, 900, 100); S = M.gaussian_sim(X, MULT)
    h = M.hardness(S, y); rc.append(h[y == 1].mean() / h[y == 0].mean())
    Sp = (S * (y[:, None] == y[None])).sum(1); Sm = (S * (y[:, None] != y[None])).sum(1)
    hu = Sm / (Sp + Sm); ru.append(hu[y == 1].mean() / hu[y == 0].mean())
out['T5'] = dict(corrected=M.boot_ci(np.array(rc)), uncorrected=M.boot_ci(np.array(ru)))
report('T5 minority/majority mean hardness', 0.8 <= np.mean(rc) <= 1.25, f'corrected {np.mean(rc):.2f}, uncorrected {np.mean(ru):.2f}')

# ---------------------------------------------------------------- T6 copies
r = np.random.default_rng(300)
X, y = world(r, 100, 100); ok = True; worst = 0
for cc in range(1, 11):
    for i in (0, 50, 150):
        Xc = np.vstack([X, np.repeat(X[i:i + 1], cc, 0)]); yc = np.r_[y, np.repeat(y[i], cc)]
        Sc = M.gaussian_sim(Xc, MULT); vc = M.hardness_weights(Sc, yc, BETA)
        tot = vc[i] + vc[len(y):].sum(); gi = 1 + BETA * M.hardness(Sc, yc)[i]
        ok &= tot <= gi + 1e-12 and tot <= 1 + BETA; worst = max(worst, tot)
report('T6a item + exact copies hold <= g_i <= 1+beta', ok, f'largest total {worst:.3f} (cap {1 + BETA:g})')
rel = []
for s in range(SEEDS):
    r = np.random.default_rng(400 + s)
    X, y = world(r, 500, 500); sub = r.choice(1000, 200, replace=False)
    Xc = np.vstack([X] + [X[sub] + r.normal(0, .02, (200, 2)) for _ in range(3)]); yc = np.r_[y, np.tile(y[sub], 3)]
    mask = np.zeros(len(yc), bool); mask[sub] = True; mask[1000:] = True
    Sc = M.gaussian_sim(Xc, MULT)
    sw = M.weights_from_sim(Sc); sh = M.hardness_weights(Sc, yc, BETA)
    rel.append((sh[mask].sum() / sh.sum()) / (sw[mask].sum() / sw.sum()) - 1)
out['T6b'] = M.boot_ci(np.array(rel))
report('T6b padded subset weight share, SW-H vs SW', abs(np.mean(rel)) <= .25 and np.abs(rel).max() <= .25,
       f'relative difference mean {np.mean(rel):+.3f}, range [{min(rel):+.3f}, {max(rel):+.3f}] (count share 0.20 -> 0.50)')

# ---------------------------------------------------------------- T7 label noise (descriptive)
shw, shh, cnt = [], [], []
for s in range(SEEDS):
    r = np.random.default_rng(500 + s)
    X, y = world(r, 500, 500); flip = r.choice(1000, 50, replace=False); yn = y.copy(); yn[flip] ^= 1
    S = M.gaussian_sim(X, MULT); sw = M.weights_from_sim(S); sh = M.hardness_weights(S, yn, BETA)
    shw.append(sw[flip].sum() / sw.sum()); shh.append(sh[flip].sum() / sh.sum())
out['T7'] = dict(plain=M.boot_ci(np.array(shw)), hard=M.boot_ci(np.array(shh)))
lines.append(f'INFO T7 flipped labels (5% of items): weight share plain SW {np.mean(shw):.3f}, SW-H {np.mean(shh):.3f}'); print(lines[-1])

os.makedirs('results/h0', exist_ok=True)
json.dump(dict(out=out, lines=lines, beta=BETA, mult=MULT), open('results/h0/h0_summary.json', 'w'), indent=1)
