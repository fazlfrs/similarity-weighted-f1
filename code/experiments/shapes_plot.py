"""Six-shapes illustration for Section 3: python3 shapes_plot.py -> results/shapes/shapes_figure.png
Objects, positions, model answers and width are those of the simulator (sw_f1_shapes.html);
weights follow eq. (1) of the paper with lambda = 1 (one vote per case; the lambda = 0.5 version was used in an earlier draft)."""
import os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import RegularPolygon, Rectangle

BLUE, ORANGE, INK, MUTED, LINE = '#2a78d6', '#eb6834', '#15181d', '#6f7782', '#dde1e7'
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold'})
LAM, SIG = 1.0, 60.0
# id, x, y (screen coordinates), class (1 = triangle, positive), model correct
BASE = [('O1', 410, 130, 1, 1), ('O2', 500, 290, 1, 0), ('O3', 370, 170, 1, 1),
        ('O4', 140, 120, 0, 1), ('O5', 280, 230, 0, 0), ('O6', 180, 160, 0, 1)]
SIDE = {'O1': (44, 0, 'left'), 'O2': (-46, 0, 'right'), 'O3': (-24, 0, 'right'),
        'O4': (-24, 0, 'right'), 'O5': (0, 36, 'center'), 'O6': (24, 0, 'left')}   # label offset per object
OFF = [(-24, -20), (24, -20), (-22, 22), (22, 22)]


def scores(objs):
    X = np.array([[o[1], o[2]] for o in objs], float)
    c = np.array([o[3] for o in objs]); ok = np.array([o[4] for o in objs])
    K = np.exp(-((X[:, None] - X[None]) ** 2).sum(-1) / (2 * SIG ** 2))
    same = c[:, None] == c[None]
    w = 1 / (1 + (K * same).sum(1) - 1 + LAM * (K * ~same).sum(1))
    pred = np.where(ok == 1, c, 1 - c)

    def f1(wt):
        tp = wt[(c == 1) & (pred == 1)].sum(); fp = wt[(c == 0) & (pred == 1)].sum(); fn = wt[(c == 1) & (pred == 0)].sum()
        p, r = tp / (tp + fp), tp / (tp + fn); return 2 * p * r / (p + r)
    return K, w, f1(np.ones(len(objs))), f1(w)


def with_copies(src):
    s = next(o for o in BASE if o[0] == src)
    return BASE + [(src + 'c', s[1] + dx, s[2] + dy, s[3], s[4]) for dx, dy in OFF]


def draw(ax, objs, title):
    K, w, f, swf = scores(objs)
    n = len(objs)
    for i in range(n):
        for j in range(i + 1, n):
            if K[i, j] > 0.1 and not (objs[i][0].endswith('c') or objs[j][0].endswith('c')):
                ax.plot([objs[i][1], objs[j][1]], [objs[i][2], objs[j][2]], color=MUTED, lw=4 * K[i, j], alpha=.55, zorder=1)
    ax.axvline(320, color=LINE, lw=1, ls=(0, (4, 4)), zorder=0)
    for i, (oid, x, y, c, ok) in enumerate(objs):
        copy = oid.endswith('c')
        r = 6 + 11 * np.sqrt(w[i])                      # area grows with the weight
        col = BLUE if c == 1 else ORANGE
        kw = dict(facecolor=col if ok else 'white', edgecolor=col, lw=2, alpha=.45 if copy else 1, zorder=3)
        if c == 1:
            ax.add_patch(RegularPolygon((x, y), 3, radius=r * 1.15, orientation=np.pi, **kw))
        else:
            ax.add_patch(Rectangle((x - r * .85, y - r * .85), 1.7 * r, 1.7 * r, **kw))
        if not copy:
            dx, dy, ha = SIDE[oid]
            ax.text(x + dx, y + dy, oid, ha=ha, va='bottom', fontsize=9, color=INK, fontweight='bold', zorder=4)
            ax.text(x + dx, y + dy, f'w {w[i]:.2f}', ha=ha, va='top', fontsize=8.5, color=MUTED, zorder=4)
    cp = [i for i, o in enumerate(objs) if o[0].endswith('c')]
    note = f'    (copies: w ≈ {np.mean(w[cp]):.2f} each)' if cp else ''
    ax.set_xlim(80, 560); ax.set_ylim(350, 85); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(title, loc='left')
    ax.text(.0, -.04, f'F1 {f:.2f}    SW-F1 {swf:.2f}' + note, transform=ax.transAxes, fontsize=10.5, color=INK, va='top')


fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.6))
draw(axs[0], BASE, '(a) Six objects')
draw(axs[1], with_copies('O1'), '(b) + 4 copies of O1 (correct)')
draw(axs[2], with_copies('O2'), '(c) + 4 copies of O2 (missed)')
h = [Rectangle((0, 0), 1, 1, fc=BLUE, ec=BLUE), Rectangle((0, 0), 1, 1, fc=ORANGE, ec=ORANGE),
     Rectangle((0, 0), 1, 1, fc='white', ec=MUTED, lw=2)]
fig.legend(h, ['triangle (positive class)', 'square', 'hollow: model wrong'], loc='lower center', ncol=3,
           frameon=False, fontsize=9, bbox_to_anchor=(.5, .1))
fig.tight_layout(rect=(0, .03, 1, 1))
os.makedirs('results/shapes', exist_ok=True)
fig.savefig('results/shapes/shapes_figure.png', dpi=160, bbox_inches='tight')
for objs, name in [(BASE, 'a'), (with_copies('O1'), 'b'), (with_copies('O2'), 'c')]:
    K, w, f, swf = scores(objs); print(name, np.round(w, 2), f'F1 {f:.3f} SW-F1 {swf:.3f}')
