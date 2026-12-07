"""H1 toy checks for the two-kernel hardness weighting (protocol: knowledgebase.md 2.23, fixed before running).
python3 h1_twokernel.py -> results/h1/h1_summary.json and printed PASS/FAIL lines."""
import os, json, numpy as np
from scipy.special import logsumexp
import sw_metrics as M

BETA, HMULT, SEEDS = 2.0, 0.4, 20
COPY_RULES = {'0.02med': ('med', .02), '0.01med': ('med', .01), '0.05med': ('med', .05), '0.5nn10': ('nn', .5)}
PRIMARY = '0.02med'
out, lines = {}, []


def report(name, ok, msg):
    lines.append(f"{'PASS' if ok else 'FAIL'} {name}: {msg}"); print(lines[-1])


def info(msg):
    lines.append('INFO ' + msg); print(lines[-1])


def copy_kernel(X, rule):
    kind, c = COPY_RULES[rule]
    D2 = M.sq_dists(X); D = np.sqrt(D2)
    if kind == 'med':
        sig = c * np.median(D[np.triu_indices(len(X), 1)])
    else:
        sig = c * np.median(np.sort(D, 1)[:, 10])
    return np.exp(-D2 / (2 * sig * sig))


def weights(X, y, rule=PRIMARY, beta=BETA, imp='linear'):
    wc = M.weights_from_sim(copy_kernel(X, rule))
    h = M.hardness(M.gaussian_sim(X, HMULT), y)
    g = h if imp == 'linear' else 2 * np.minimum(h, 1 - h)
    return wc * (1 + beta * g), wc


def world_A(r, n0=500, n1=500):
    X = np.vstack([r.normal([-1, 0], 1, (n0, 2)), r.normal([1, 0], 1, (n1, 2))])
    y = np.r_[np.zeros(n0, int), np.ones(n1, int)]
    p1 = 1 / (1 + np.exp(-2 * X[:, 0]))
    return X, y, np.minimum(p1, 1 - p1)


def world_B(r, n=1000, d=8):
    shares = np.array([.70, .15, .10, .05])
    C = r.uniform(-1.6, 1.6, (2, 4, d))
    Xs, ys = [], []
    for c in (0, 1):
        k = r.choice(4, n // 2, p=shares)
        Xs.append(C[c, k] + r.normal(0, 1, (n // 2, d))); ys.append(np.full(n // 2, c))
    X, y = np.vstack(Xs), np.concatenate(ys)
    ll = np.stack([logsumexp(np.log(shares)[None] - .5 * ((X[:, None, :] - C[c][None]) ** 2).sum(-1), 1) for c in (0, 1)], 1)
    p1 = 1 / (1 + np.exp(ll[:, 0] - ll[:, 1]))
    return X, y, np.minimum(p1, 1 - p1)


WORLDS = {'A_2d': world_A, 'B_8d': world_B}

# ---------------------------------------------------------------- T4 separation
for wn, wf in WORLDS.items():
    gaps = {}
    for s in range(SEEDS):
        r = np.random.default_rng(1000 + s)
        X, y, bh = wf(r); o = np.argsort(bh)
        pE = y.copy(); pE[o[-100:]] ^= 1
        pH = y.copy(); pH[r.choice(o[:500], 100, replace=False)] ^= 1
        S4 = M.gaussian_sim(X, HMULT); h = M.hardness(S4, y)
        cand = {'plain SW 0.4': M.weights_from_sim(S4), 'hardness only': 1 + BETA * h, 'H0 (w 0.4 x hard)': M.weights_from_sim(S4) * (1 + BETA * h)}
        for rule in COPY_RULES:
            cand[f'two-kernel {rule} linear'] = weights(X, y, rule)[0]
        cand[f'two-kernel {PRIMARY} boundary'] = weights(X, y, PRIMARY, imp='boundary')[0]
        for k, v in cand.items():
            gaps.setdefault(k, []).append(M.scores(y, pH, v)['acc'] - M.scores(y, pE, v)['acc'])
    out[f'T4_{wn}'] = {k: dict(gap=M.boot_ci(np.array(v)), wins=int((np.array(v) > 0).sum())) for k, v in gaps.items()}
    prim = np.array(gaps[f'two-kernel {PRIMARY} linear'])
    report(f'T4 separation, world {wn}', (prim > 0).sum() >= 19, f'{(prim > 0).sum()}/20 seeds, gap H-E {prim.mean():+.3f}')
    for k, v in gaps.items():
        info(f'  {wn} {k:32s} gap {np.mean(v):+.3f}  H>E {(np.array(v) > 0).sum()}/20')

# ---------------------------------------------------------------- T6 copies
r = np.random.default_rng(1300)
X, y, _ = world_A(r, 100, 100); worst = 0
for cc in range(1, 11):
    for i in (0, 50, 150):
        Xc = np.vstack([X, np.repeat(X[i:i + 1], cc, 0)]); yc = np.r_[y, np.repeat(y[i], cc)]
        v, _ = weights(Xc, yc); worst = max(worst, v[i] + v[len(y):].sum())
report('T6a item + exact copies hold <= 1+beta', worst <= 1 + BETA, f'largest total {worst:.3f}')
for wn, wf in WORLDS.items():
    sh = {}
    for s in range(SEEDS):
        r = np.random.default_rng(1400 + s)
        X, y, _ = wf(r); sub = r.choice(1000, 200, replace=False); d = X.shape[1]
        Xc = np.vstack([X] + [X[sub] + r.normal(0, .02, (200, d)) for _ in range(3)]); yc = np.r_[y, np.tile(y[sub], 3)]
        m = np.zeros(len(yc), bool); m[sub] = True; m[1000:] = True
        cand = {'plain SW 0.4': M.weights_from_sim(M.gaussian_sim(Xc, HMULT))}
        for rule in COPY_RULES:
            cand[f'two-kernel {rule}'] = weights(Xc, yc, rule)[0]
        for k, v in cand.items():
            sh.setdefault(k, []).append(v[m].sum() / v.sum())
    out[f'T6b_{wn}'] = {k: M.boot_ci(np.array(v)) for k, v in sh.items()}
    p = np.mean(sh[f'two-kernel {PRIMARY}'])
    report(f'T6b padded share, world {wn}', p < .35, f'{p:.3f} (count 0.50, ideal 0.20)')
    for k, v in sh.items():
        info(f'  {wn} {k:22s} padded share {np.mean(v):.3f}')

# ---------------------------------------------------------------- T5 class size
rc = []
for s in range(SEEDS):
    r = np.random.default_rng(1500 + s); X, y, _ = world_A(r, 900, 100)
    h = M.hardness(M.gaussian_sim(X, HMULT), y); rc.append(h[y == 1].mean() / h[y == 0].mean())
out['T5'] = M.boot_ci(np.array(rc))
report('T5 minority/majority mean hardness', .8 <= np.mean(rc) <= 1.25, f'{np.mean(rc):.2f}')

# ---------------------------------------------------------------- T7 label noise, T8 clean copy weights
for wn, wf in WORLDS.items():
    base, lin, bnd, dev = [], [], [], []
    for s in range(SEEDS):
        r = np.random.default_rng(1600 + s)
        X, y, _ = wf(r); flip = r.choice(1000, 50, replace=False); yn = y.copy(); yn[flip] ^= 1
        vl, wc = weights(X, yn); vb, _ = weights(X, yn, imp='boundary')
        base.append(wc[flip].sum() / wc.sum()); lin.append(vl[flip].sum() / vl.sum()); bnd.append(vb[flip].sum() / vb.sum())
        dev.append(np.abs(wc - 1).mean())
    out[f'T7_{wn}'] = dict(copy_only=M.boot_ci(np.array(base)), linear=M.boot_ci(np.array(lin)), boundary=M.boot_ci(np.array(bnd)))
    out[f'T8_{wn}'] = M.boot_ci(np.array(dev))
    report(f'T7 label noise, boundary variant, world {wn}', np.mean(bnd) <= 1.2 * np.mean(base),
           f'flipped share: copy weights {np.mean(base):.3f}, linear {np.mean(lin):.3f}, boundary {np.mean(bnd):.3f}')
    info(f'T8 {wn}: mean |copy weight - 1| on a clean test {np.mean(dev):.3f}')

os.makedirs('results/h1', exist_ok=True)
json.dump(dict(out=out, lines=lines, beta=BETA, primary=PRIMARY), open('results/h1/h1_summary.json', 'w'), indent=1)
