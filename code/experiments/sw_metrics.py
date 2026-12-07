"""SW-F1 core: similarity weights, weighted P/R/F1/accuracy, and the statistics used in the experiments.

weight_i = 1 / sum_j k(x_i, x_j)   (row total of the similarity table, self included)
SW-precision = sum_TP w / (sum_TP w + sum_FP w);  SW-recall = sum_TP w / (sum_TP w + sum_FN w)
Run `python3 sw_metrics.py` to execute the E0 property tests.
"""
import numpy as np
from scipy.stats import rankdata, kendalltau


# ---------------------------------------------------------------- similarity and weights
def sq_dists(X):
    X = np.asarray(X, float)
    n2 = (X * X).sum(1)
    with np.errstate(all='ignore'):          # numpy 2.0 + macOS Accelerate emits spurious matmul warnings; result verified exact
        G = X @ X.T
    return np.maximum(n2[:, None] + n2[None, :] - 2 * G, 0.0)


def gaussian_sim(X, mult=1.0):
    """Gaussian kernel with sigma = mult x median pairwise distance (label-free width rule)."""
    D2 = sq_dists(X)
    med = np.median(np.sqrt(D2[np.triu_indices(len(X), 1)]))
    sig = mult * med
    return np.exp(-D2 / (2 * sig * sig))


def knn_sim(X, k=7):
    """Self-tuning kernel (local width): sigma_i = distance to the k-th nearest other item; S_ij = exp(-d^2 / (2 sigma_i sigma_j))."""
    D2 = sq_dists(X)
    d = np.sqrt(np.sort(D2, 1)[:, min(k, len(X) - 1)])
    d = np.maximum(d, 1e-6 * np.median(np.sqrt(D2[np.triu_indices(len(X), 1)])))
    return np.exp(-D2 / (2 * d[:, None] * d[None, :]))


def weights_from_sim(S):
    return 1.0 / np.asarray(S).sum(1)


def sw_weights(X, mult=1.0):
    return weights_from_sim(gaussian_sim(X, mult))


def n_eff(w):
    w = np.asarray(w, float)
    return w.sum() ** 2 / (w ** 2).sum()


# ---------------------------------------------------------------- scores
def scores(y, pred, w=None, pos=1):
    """Weighted accuracy, precision, recall, F1 for the positive class (w=None gives the traditional scores)."""
    y, pred = np.asarray(y), np.asarray(pred)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    tp = w[(y == pos) & (pred == pos)].sum()
    fp = w[(y != pos) & (pred == pos)].sum()
    fn = w[(y == pos) & (pred != pos)].sum()
    # zero_division = 0 (scikit-learn default): no positive predictions -> precision 0; no positives -> recall 0
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return dict(acc=float(w[y == pred].sum() / w.sum()), p=float(p), r=float(r), f1=float(f))


def balanced_acc(y, pred):
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def class_aware_weights(S, y):
    """Look-alikes must also share the class: tiny width -> accuracy, huge width -> balanced accuracy."""
    y = np.asarray(y)
    return weights_from_sim(np.asarray(S) * (y[:, None] == y[None, :]))


def combined_weights(S, y, lam=0.5):
    """w_i = 1 / (sum_j k_ij [same class] + lam * sum_j k_ij [other class]) = 1 / (1 + S+ + lam S-).
    lam = 1: plain SW (variety only); lam = 0: class-aware SW (items near the other class count more)."""
    y = np.asarray(y); same = (y[:, None] == y[None, :])
    return weights_from_sim(np.asarray(S) * np.where(same, 1.0, lam))


def sw_balanced(y, pred, w):
    """Balanced accuracy with SW weights inside each class (mean over classes of the weighted class accuracy)."""
    y, pred, w = np.asarray(y), np.asarray(pred), np.asarray(w, float)
    return float(np.mean([(w[y == c] * (pred[y == c] == c)).sum() / w[y == c].sum() for c in np.unique(y)]))


def partial_spearman_multi(x, y, Zs):
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([np.ones(len(rx))] + [rankdata(z) for z in Zs])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    if ex.std() < 1e-12 or ey.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(ex, ey)[0, 1])


# ---------------------------------------------------------------- statistics
def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    Z = np.column_stack([np.ones_like(rz), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    if ex.std() == 0 or ey.std() == 0:
        return np.nan
    return float(np.corrcoef(ex, ey)[0, 1])


def who_was_right(score, base, ood):
    """Pairs where score and base disagree on the order and OOD has a clear order: count when score sides with OOD."""
    right = wrong = 0
    n = len(score)
    for i in range(n):
        for j in range(i + 1, n):
            a = np.sign(score[i] - score[j]); b = np.sign(base[i] - base[j]); o = np.sign(ood[i] - ood[j])
            if a != 0 and b != 0 and a != b and o != 0:
                right += a == o; wrong += a != o
    return int(right), int(wrong)


def regret(score, ood):
    """OOD accuracy lost by deploying the model the score ranks first (ties: mean over tied top models)."""
    score, ood = np.asarray(score), np.asarray(ood)
    top = score >= score.max() - 1e-12
    return float(ood.max() - ood[top].mean())


def boot_ci(v, B=5000, seed=0):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    means = rng.choice(v, (B, len(v))).mean(1)
    return [float(v.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def kendall(a, b):
    t = kendalltau(a, b).correlation
    return float(t) if np.isfinite(t) else np.nan


# ---------------------------------------------------------------- E0 property tests
# ---------------------------------------------------------------- hardness weighting (H0, 2026-11-21)
def hardness(S, y):
    """Model-free hardness h_i in [0,1): kernel posterior of the other classes at x_i with equal class priors.
    d_c(i) = sum_{j in c} k_ij / n_c (self included in its own class); h_i = 1 - d_{y_i}(i) / sum_c d_c(i)."""
    S, y = np.asarray(S, float), np.asarray(y)
    cls = np.unique(y)
    D = np.stack([S[:, y == c].sum(1) / (y == c).sum() for c in cls], 1)
    own = D[np.arange(len(y)), np.searchsorted(cls, y)]
    return 1.0 - own / D.sum(1)


def hardness_weights(S, y, beta=2.0):
    """v_i = w_i (1 + beta h_i): redundancy weight (plain SW) times importance; beta = 0 gives plain SW."""
    return weights_from_sim(S) * (1.0 + beta * hardness(S, y))


def two_kernel_weights(Sc, Sh, y, beta=2.0, imp='boundary'):
    """H1/H2 score SW-H: copy weight from a narrow kernel Sc times importance from hardness on the kernel Sh.
    imp='boundary': g = 2 min(h, 1-h) (peaks at the class boundary); imp='linear': g = h."""
    h = hardness(Sh, y)
    g = 2 * np.minimum(h, 1 - h) if imp == 'boundary' else h
    return weights_from_sim(Sc) * (1.0 + beta * g)


def hardness_rival(S, y):
    """Rival hardness h_r = d_rival / (d_own + d_rival), d_rival = densest other class (equal priors); equals hardness() for two classes."""
    S, y = np.asarray(S, float), np.asarray(y)
    cls = np.unique(y)
    D = np.stack([S[:, y == c].sum(1) / (y == c).sum() for c in cls], 1)
    j = np.searchsorted(cls, y); own = D[np.arange(len(y)), j].copy()
    D[np.arange(len(y)), j] = -np.inf
    rival = D.max(1)
    return rival / (own + rival)


def importance(Sh, y, kind):
    """H4 candidates: L linear, B boundary, RB rival boundary, RC rival capped, MB multi-class boundary."""
    K = len(np.unique(y))
    if kind in ('L', 'B', 'MB'):
        h = hardness(Sh, y)
        if kind == 'L':
            return h
        if kind == 'B':
            return 2 * np.minimum(h, 1 - h)
        hs = 1 - 1 / K
        return np.where(h <= hs, h / hs, (1 - h) / (1 - hs))
    hr = hardness_rival(Sh, y)
    return 2 * np.minimum(hr, 1 - hr) if kind == 'RB' else np.minimum(2 * hr, 1.0)


def _e0():
    rng = np.random.default_rng(0)
    out = []

    def check(name, cond, detail=''):
        out.append((name, bool(cond), detail))

    n = 60
    X = rng.normal(size=(n, 2)); y = (X[:, 0] + .5 * rng.normal(size=n) > 0).astype(int)
    pred = (X[:, 0] + X[:, 1] * .8 > 0).astype(int)
    g = rng.integers(0, 4, n)

    # P1 identity similarity gives the traditional scores
    w = weights_from_sim(np.eye(n)); a, b = scores(y, pred, w), scores(y, pred)
    check('identity similarity = traditional P/R/F1/acc', all(np.isclose(a[k], b[k]) for k in a))
    # P2 same-class similarity gives balanced accuracy
    w = weights_from_sim((y[:, None] == y[None, :]).astype(float))
    check('same-class similarity = balanced accuracy', np.isclose(scores(y, pred, w)['acc'], balanced_acc(y, pred)))
    # P3 same-group similarity gives group-averaged accuracy
    w = weights_from_sim((g[:, None] == g[None, :]).astype(float))
    ga = np.mean([np.mean(pred[g == k] == y[g == k]) for k in np.unique(g)])
    check('same-group similarity = mean of group accuracies', np.isclose(scores(y, pred, w)['acc'], ga))
    # P4 tiny width -> traditional, huge width -> traditional
    for m, lab in [(1e-4, 'tiny'), (1e4, 'huge')]:
        a = scores(y, pred, sw_weights(X, m))
        check(f'{lab} width = traditional scores', all(np.isclose(a[k], b[k], atol=1e-6) for k in a))
    # P5 duplicating the whole test set k times changes nothing
    w1 = sw_weights(X, 1.0); a = scores(y, pred, w1)
    X3, y3, p3 = np.tile(X, (3, 1)), np.tile(y, 3), np.tile(pred, 3)
    S3 = np.exp(-sq_dists(X3) / (2 * (1.0 * np.median(np.sqrt(sq_dists(X)[np.triu_indices(n, 1)]))) ** 2))
    a3 = scores(y3, p3, weights_from_sim(S3))
    check('whole test set duplicated 3x: SW scores unchanged', all(np.isclose(a[k], a3[k]) for k in a))
    # P6 one-vote cap: an item plus any number of exact copies never holds more than one vote
    for k in [1, 5, 50]:
        Xd = np.vstack([X, np.repeat(X[:1], k, 0)])
        S = gaussian_sim(Xd, 1.0); wd = weights_from_sim(S)
        group = np.r_[[0], np.arange(n, n + k)]
        check(f'item + {k} exact copies hold <= 1 vote', wd[group].sum() <= 1 + 1e-12, f'{wd[group].sum():.3f}')
    # P7 bounds
    for m in [.1, .5, 1, 2, 5]:
        a = scores(y, pred, sw_weights(X, m))
        check(f'scores in [0,1] at width {m}', all(0 <= a[k] <= 1 for k in a))
    # P9 combined weights: lam = 1 is plain SW, lam = 0 is class-aware SW, lam = 0.5 lies between them
    S = gaussian_sim(X, 0.4)
    check('combined lam=1 = plain SW weights', np.allclose(combined_weights(S, y, 1.0), weights_from_sim(S)))
    check('combined lam=0 = class-aware weights', np.allclose(combined_weights(S, y, 0.0), class_aware_weights(S, y)))
    wm = combined_weights(S, y, 0.5)
    check('combined lam=0.5 between the two', np.all(wm >= weights_from_sim(S) - 1e-12) and np.all(wm <= class_aware_weights(S, y) + 1e-12))
    # P8 N_eff between 1 and n, equal to n for equal weights
    w = sw_weights(X, 1.0)
    check('1 <= N_eff <= n, N_eff(equal)=n', 1 <= n_eff(w) <= n and np.isclose(n_eff(np.ones(n)), n), f'N_eff={n_eff(w):.1f} of {n}')
    return out


if __name__ == '__main__':
    import json, os, sys
    res = _e0()
    for name, ok, d in res:
        print(('PASS ' if ok else 'FAIL ') + name + (f'  ({d})' if d else ''))
    print(f'{sum(ok for _, ok, _ in res)}/{len(res)} passed')
    if len(sys.argv) > 1:
        json.dump([dict(test=n_, passed=o, detail=d) for n_, o, d in res], open(os.path.join(sys.argv[1], 'e0_results.json'), 'w'), indent=1)
    sys.exit(0 if all(ok for _, ok, _ in res) else 1)
