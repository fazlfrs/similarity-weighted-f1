"""All paper figures at their printed size (text width 5.4 in, 8-pt text), as vector PDF plus a PNG preview.
Same data as the earlier per-experiment plot scripts; one colour per score across figures (Okabe-Ito based).
python3 paper_figures.py [OUTDIR] -> OUTDIR/fig01_shapes.pdf ... fig09_shift_images.pdf (default results/paper_figs)"""
import json, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import RegularPolygon, Rectangle, Patch
from matplotlib.lines import Line2D
import sw_metrics as M

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, 'paper_figs')
W = 5.4                                                   # printed text width (in)
INK, MUTED, LINE = '#1a1a1a', '#555555', '#cfcfcf'
ACC = '#7a7a7a'                                           # accuracy / F1 / unweighted
COPY, W04, W10 = '#0072B2', '#56B4E9', '#A6D4F2'          # SW-accuracy (lambda = 1) at the copy width, 0.4x, 1.0x the median
KNN = '#E69F00'                                           # local nearest-neighbour width
HALF, AWARE = '#CC79A7', '#009E73'                        # lambda = 0.5, class-aware lambda = 0
BAL = '#D55E00'                                           # balanced accuracy
POS, NEG = '#0072B2', '#E69F00'                           # classes in the toy figure
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.labelsize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6, 'axes.edgecolor': MUTED,
    'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK, 'text.color': INK,
    'lines.linewidth': 1.0, 'pdf.fonttype': 42, 'ps.fonttype': 42})
J = lambda p: json.load(open(os.path.join(R, p)))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=300)
    plt.close(fig)


def ci_dots(a, x, v, color, marker='o', label=None, ms=3.6, filled=True):
    v = np.asarray(v, float)
    a.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=marker, color=color, ms=ms, lw=.9, capsize=0,
               mfc=color if filled else 'white', mec=color, mew=.9, label=label)


def ci_bars(a, x, v, color, label=None, width=.36, edge=None, fill=True):
    v = np.asarray(v, float)
    a.bar(x, v[:, 0], width, color=color if fill else 'white', edgecolor=edge or color, lw=.7, label=label, zorder=2)
    a.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='none', ecolor=INK, lw=.6, capsize=1.2, zorder=3)


def zero(a):
    a.axhline(0, color=MUTED, lw=.6, zorder=1)


# ---------------------------------------------------------------- Fig. 1: six shapes
SIG = 60.0
BASE = [('O1', 410, 130, 1, 1), ('O2', 500, 290, 1, 0), ('O3', 370, 170, 1, 1),
        ('O4', 140, 120, 0, 1), ('O5', 280, 230, 0, 0), ('O6', 180, 160, 0, 1)]
SIDE = {'O1': (48, 0, 'left'), 'O2': (-36, 0, 'right'), 'O3': (-24, 0, 'right'),
        'O4': (-24, 0, 'right'), 'O5': (-24, 0, 'right'), 'O6': (24, 0, 'left')}
OFF = [(-24, -20), (24, -20), (-22, 22), (22, 22)]


def toy_scores(objs):
    X = np.array([[o[1], o[2]] for o in objs], float); c = np.array([o[3] for o in objs]); ok = np.array([o[4] for o in objs])
    K = np.exp(-((X[:, None] - X[None]) ** 2).sum(-1) / (2 * SIG ** 2)); w = 1 / K.sum(1)
    pred = np.where(ok == 1, c, 1 - c)

    def f1(wt):
        tp = wt[(c == 1) & (pred == 1)].sum(); fp = wt[(c == 0) & (pred == 1)].sum(); fn = wt[(c == 1) & (pred == 0)].sum()
        p, r = tp / (tp + fp), tp / (tp + fn); return 2 * p * r / (p + r)
    return K, w, f1(np.ones(len(objs))), f1(w)


def with_copies(src):
    s = next(o for o in BASE if o[0] == src)
    return BASE + [(src + 'c', s[1] + dx, s[2] + dy, s[3], s[4]) for dx, dy in OFF]


def toy_panel(ax, objs, title):
    K, w, f, swf = toy_scores(objs); n = len(objs)
    for i in range(n):
        for j in range(i + 1, n):
            if K[i, j] > .1 and not (objs[i][0].endswith('c') or objs[j][0].endswith('c')):
                ax.plot([objs[i][1], objs[j][1]], [objs[i][2], objs[j][2]], color=ACC, lw=2.5 * K[i, j], alpha=.6, zorder=1)
    ax.axvline(320, color=LINE, lw=.6, ls=(0, (3, 3)), zorder=0)
    for i, (oid, x, y, c, ok) in enumerate(objs):
        copy = oid.endswith('c'); r = 5 + 9 * np.sqrt(w[i]); col = POS if c == 1 else NEG
        kw = dict(facecolor=col if ok else 'white', edgecolor=col, lw=1.1, alpha=.45 if copy else 1, zorder=3)
        if c == 1:
            ax.add_patch(RegularPolygon((x, y), 3, radius=r * 1.15, orientation=np.pi, **kw))
        else:
            ax.add_patch(Rectangle((x - r * .85, y - r * .85), 1.7 * r, 1.7 * r, **kw))
        if not copy:
            dx, dy, ha = SIDE[oid]
            ax.text(x + dx, y + dy, oid, ha=ha, va='bottom', fontsize=7, fontweight='bold', zorder=4)
            ax.text(x + dx, y + dy, f'{w[i]:.2f}', ha=ha, va='top', fontsize=7, color=MUTED, zorder=4)
    ax.set_xlim(70, 570); ax.set_ylim(335, 80); ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title, fontsize=8)
    ax.text(0, -.02, f'F1 {f:.2f}   SW-F1 {swf:.2f}', transform=ax.transAxes, fontsize=7.5, va='top')


def fig_shapes():
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.85))
    toy_panel(axs[0], BASE, '(a) Six objects'); toy_panel(axs[1], with_copies('O1'), '(b) + 4 copies of O1')
    toy_panel(axs[2], with_copies('O2'), '(c) + 4 copies of O2')
    h = [Rectangle((0, 0), 1, 1, fc=POS, ec=POS), Rectangle((0, 0), 1, 1, fc=NEG, ec=NEG), Rectangle((0, 0), 1, 1, fc='white', ec=MUTED, lw=1)]
    fig.legend(h, ['triangle (positive class)', 'square', 'hollow: model wrong'], loc='lower center', ncol=3, bbox_to_anchor=(.5, -.01))
    fig.subplots_adjust(left=.01, right=.99, top=.93, bottom=.13, wspace=.05); save(fig, 'fig01_shapes')


# ---------------------------------------------------------------- Fig. 2: copies on ten tabular sets
ORDER = ['cancer', 'heart', 'diabetes', 'spambase', 'phoneme', 'magic', 'qsar-biodeg', 'kc1', 'ozone-level-8hr', 'blood-transfusion']
NAMES = ['cancer', 'heart', 'diabetes', 'spambase', 'phoneme', 'MAGIC', 'qsar', 'kc1', 'ozone', 'blood']


def fig_copies():
    t = pd.read_csv(os.path.join(R, 'c0_copy/c0_per_seed.csv')); t = t[(t.scenario == 'targeted') & (t.copies == 3)]
    fig, a = plt.subplots(figsize=(W, 2.5))
    for k, (col, lab, c, mk) in enumerate([('rankgain_acc', 'accuracy', ACC, 'o'), ('rankgain_sw_plain', 'SW-accuracy, width 0.4', W04, 'D'),
                                           ('rankgain_sw_copy', 'SW-accuracy, copy width', COPY, 's')]):
        v = [M.boot_ci(t[t.dataset == d][col]) for d in ORDER]
        ci_dots(a, np.arange(len(ORDER)) + (k - 1) * .24, v, c, marker=mk, label=lab)
    zero(a); a.axvline(5.5, color=LINE, lw=.6, ls=(0, (3, 3)))
    a.text(2.5, 1.0, 'design sets', transform=a.get_xaxis_transform(), ha='center', va='bottom', color=MUTED, fontsize=7.5)
    a.text(7.5, 1.0, 'further sets', transform=a.get_xaxis_transform(), ha='center', va='bottom', color=MUTED, fontsize=7.5)
    a.set_xticks(range(len(ORDER)), NAMES, rotation=30, ha='right', rotation_mode='anchor'); a.tick_params(axis='x', length=0); a.set_ylabel('places the target climbs')
    a.legend(loc='lower center', ncol=3, bbox_to_anchor=(.5, 1.06), handletextpad=.3, columnspacing=1.2)
    fig.subplots_adjust(left=.09, right=.99, top=.82, bottom=.18); save(fig, 'fig02_copies')


# ---------------------------------------------------------------- Fig. 3: widths on the six design sets
DS = ['cancer', 'heart', 'diabetes', 'spambase', 'phoneme', 'magic']


def fig_widths():
    e2 = pd.read_csv(os.path.join(R, 'e2/e2_per_seed.csv')); c0 = pd.read_csv(os.path.join(R, 'c0_copy/c0_per_seed.csv'))
    e2, c0 = e2[e2.dataset.isin(DS)], c0[c0.dataset.isin(DS)]
    t2, t0 = e2[(e2.scenario == 'targeted') & (e2.copies == 3)], c0[(c0.scenario == 'targeted') & (c0.copies == 3)]
    pooled = lambda d, col: M.boot_ci(d.groupby('seed')[col].mean())
    rows = [('accu-\nracy', pooled(t0, 'rankgain_acc'), ACC), ('copy\nwidth', pooled(t0, 'rankgain_sw_copy'), COPY),
            ('0.4', pooled(t2, 'rankgain_sw_g0.4'), W04), ('1.0', pooled(t2, 'rankgain_sw_g1.0'), W10), ('local\n(7-NN)', pooled(t2, 'rankgain_sw_knn7'), KNN)]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.45), gridspec_kw={'width_ratios': [1, 1.25]})
    a = axs[0]
    for i, (lab, v, c) in enumerate(rows):
        ci_bars(a, [i], [v], c, width=.62, edge=MUTED if c == W10 else None)
    a.set_xticks(range(len(rows)), [r[0] for r in rows]); a.tick_params(axis='x', length=0); a.set_ylabel('places the target climbs')
    a.set_title('(a) Targeted padding, 3 copies')
    a = axs[1]; SC = [('dense', 'typical'), ('random', 'random')]; x = np.arange(len(SC))
    dtau = lambda d, sw: M.boot_ci((d[sw] - d['tau_acc']).groupby(d.seed).mean())
    sets = [('copy width', c0, 'tau_sw_copy', COPY), ('0.4', e2, 'tau_sw_g0.4', W04), ('1.0', e2, 'tau_sw_g1.0', W10), ('local (7-NN)', e2, 'tau_sw_knn7', KNN)]
    for k, (lab, d, col, c) in enumerate(sets):
        v = [dtau(d[(d.scenario == s) & (d.copies == 3)], col) for s, _ in SC]
        ci_bars(a, x + (k - 1.5) * .2, v, c, label=lab, width=.18, edge=MUTED if c == W10 else None)
    zero(a); a.set_xticks(x, [f'{n} padding' for _, n in SC]); a.tick_params(axis='x', length=0)
    a.set_ylabel('Kendall $\\tau$ kept,\nSW-accuracy minus accuracy'); a.set_title('(b) Ranking kept, 3 copies')
    a.legend(loc='upper center', bbox_to_anchor=(.5, -.13), ncol=4, handlelength=1, columnspacing=.8, handletextpad=.4)
    fig.subplots_adjust(left=.09, right=.99, top=.9, bottom=.25, wspace=.42); save(fig, 'fig03_widths')


# ---------------------------------------------------------------- Fig. 4: image copies
LAMS = [('plain', '$\\lambda$ = 1', COPY), ('combined', '$\\lambda$ = 0.5', HALF), ('class-aware', '$\\lambda$ = 0', AWARE)]


def fig_image_copies():
    S = J('e2c/e2c_summary.json'); sims = ['dinov2 0.2', 'dinov2 0.4', 'clip 0.2', 'clip 0.4']
    XL = ['DINOv2\n0.2 (copy)', 'DINOv2\n0.4', 'CLIP\n0.2 (copy)', 'CLIP\n0.4']
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True)
    for a, key, title in zip(axs, ['targeted_x1', 'targeted_x3'], ['(a) 1 near-copy each', '(b) 3 near-copies each']):
        x = np.arange(len(sims)); acc = S[key]['acc']['rankgain']
        a.axhspan(acc[1], acc[2], color=ACC, alpha=.18, lw=0); a.axhline(acc[0], color=ACC, lw=.9, ls='--')
        for k, (l, lab, c) in enumerate(LAMS):
            ci_dots(a, x + (k - 1) * .2, [S[key][f'{s} | {l}']['rankgain'] for s in sims], c, label=lab)
        zero(a); a.set_xticks(x, XL, fontsize=7); a.tick_params(axis='x', length=0); a.set_title(title)
    axs[0].set_ylabel('places the target climbs')
    h = [Line2D([], [], color=ACC, ls='--', lw=.9)] + [Line2D([], [], color=c, marker='o', ls='', ms=3.6) for _, _, c in LAMS]
    fig.legend(h, ['accuracy (95% CI band)', 'SW-accuracy, $\\lambda$ = 1', '$\\lambda$ = 0.5', '$\\lambda$ = 0'], loc='upper center', ncol=4,
               bbox_to_anchor=(.5, 1.0), handletextpad=.3, columnspacing=1.0)
    fig.subplots_adjust(left=.09, right=.99, top=.8, bottom=.17, wspace=.08); save(fig, 'fig04_image_copies')


# ---------------------------------------------------------------- Fig. 5: hard items, design vs independent data
def fig_hardness():
    h4 = J('h4/h4_summary.json')['variants']['RB']; h5 = J('h5_tab/h5_tab_summary.json'); ce = J('h5_celeba/h5_celeba_summary.json')
    n1 = J('n1_dups/n1_summary.json')
    rows = [('Close model pairs, tabular', h4['S2_diff_tab'], h5['I5']['swh_minus_acc']),
            ('Close model pairs, images', [h4['S2_diff_wb']] * 3, ce['S2']['swh_minus_acc']),
            ('Shift: shifted accuracy', h4['wb_gain_pooled'], ce['dinov2 SW-H']['gain_test']),
            ('Shift: worst group', h4['wb_gain_wg'], ce['dinov2 SW-H']['gain_test_wg']),
            ('Ranking on new cases', None, n1['pooled']['SW-H']['novel'])]
    fig, a = plt.subplots(figsize=(W, 2.3))
    for i, (lab, d, t) in enumerate(rows):
        y = len(rows) - 1 - i
        for v, dy, mk, fc in [(d, .15, 'o', 'white'), (t, -.15, 's', INK)]:
            if v is None:
                continue
            a.plot([v[1], v[2]], [y + dy] * 2, color=INK, lw=1.1, solid_capstyle='round')
            a.plot(v[0], y + dy, mk, ms=4.2, mfc=fc, mec=INK, mew=1)
    a.axvline(0, color=MUTED, lw=.6); a.set_yticks(range(len(rows)), [r[0] for r in rows][::-1]); a.tick_params(axis='y', length=0)
    a.spines['left'].set_visible(False); a.set_xlabel('SW-H minus accuracy (95% CI over 20 seeds)')
    a.plot([], [], 'o', mfc='white', mec=INK, mew=1, ms=4.2, label='data used to design SW-H')
    a.plot([], [], 's', mfc=INK, mec=INK, ms=4.2, label='independent data')
    a.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2)
    fig.subplots_adjust(left=.29, right=.98, top=.88, bottom=.19); save(fig, 'fig05_hardness')


# ---------------------------------------------------------------- Fig. 6: synthetic worlds
SH = ['none', 'cov50', 'cov100', 'label20', 'label80', 'concept']
SHL = ['no\nshift', 'kinds\nhalf', 'kinds\nrev.', 'mix\n20%', 'mix\n80%', 'label\nrule']


def fig_synthetic():
    S, X = J('e1/e1_summary.json'), J('e1/e1_explore.json')
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.3)); x = np.arange(len(SH))
    a = axs[0, 0]
    for k, d in enumerate([2, 8]):
        ci_bars(a, x + (k - .5) * .38, [S[f'd{d}_{s}']['prho_sw'] for s in SH], COPY, label=f'{d}-D worlds', width=.36, fill=(d == 8))
    zero(a); a.set_xticks(x, SHL, fontsize=7); a.tick_params(axis='x', length=0)
    a.set_ylabel('extra signal beyond accuracy'); a.set_title('(a) SW-accuracy at 1$\\times$ the median'); a.legend(loc='upper right')
    a = axs[0, 1]
    for k, d in enumerate([2, 8]):
        v = [100 * S[f'd{d}_{s}']['sw_right_share'] for s in SH]
        a.bar(x + (k - .5) * .38, v, .36, color=COPY if d == 8 else 'white', edgecolor=COPY, lw=.7, zorder=2)
    a.axhline(50, color=MUTED, lw=.6, ls='--'); a.set_ylim(0, 100); a.set_xticks(x, SHL, fontsize=7); a.tick_params(axis='x', length=0)
    a.set_ylabel('% of disagreements won\nby SW-accuracy'); a.set_title('(b) Who wins disagreements')
    a = axs[1, 0]; m = np.array(X['mults'])
    for s, lab, sty in [('cov50', 'kinds half-way', '-'), ('cov100', 'kinds reversed', (0, (5, 1.5))), ('label80', 'class mix 80%', '--'), ('concept', 'label rule', ':')]:
        a.plot(m, np.array(X['gain_over_null'][f'd8_{s}'])[:, 0], ls=sty, color=INK, lw=1.1, label=lab)
    zero(a); a.axvline(1.0, color=MUTED, lw=.6, ls='--'); a.set_xscale('log'); a.set_xlabel('width ($\\times$ median distance)')
    a.set_ylim(-.22, .62); a.set_ylabel('gain over the no-shift level'); a.set_title('(c) 8-D worlds, by width'); a.legend(loc='upper right', handlelength=2.2, labelspacing=.25)
    a = axs[1, 1]; WD = [0.05, 0.1, 0.2, 0.4, 1.0]
    for d, sty in [(2, '--'), (8, '-')]:
        r = X['redundancy_by_width'][f'd{d}']
        a.plot(WD, [r[f'm{w}']['tau_sw'][0] for w in WD], marker='o', ms=3, ls=sty, color=COPY)
        a.axhline(r['tau_acc'][0], color=ACC, ls=sty, lw=.9)
    a.set_xscale('log'); a.set_ylim(.5, 1.02); a.set_xlabel('width ($\\times$ median distance)'); a.set_ylabel('Kendall $\\tau$ kept after copies')
    a.set_title('(d) 3 copies of the common kind')
    a.legend([Line2D([], [], color=COPY, marker='o', ms=3), Line2D([], [], color=ACC, lw=.9), Line2D([], [], color=INK, ls='--', lw=.9), Line2D([], [], color=INK, lw=.9)],
             ['SW-accuracy', 'accuracy', '2-D', '8-D'], loc='lower left', ncol=2, handlelength=2, columnspacing=.8)
    fig.subplots_adjust(left=.1, right=.99, top=.95, bottom=.1, hspace=.55, wspace=.32); save(fig, 'fig06_synthetic')


# ---------------------------------------------------------------- Fig. 7: tabular shift
TASKS = {'pubcov': 'public coverage', 'employment': 'employment', 'readmission': 'readmission', 'hypertension': 'hypertension'}


def fig_shift_tabular():
    A, B = J('e3/e3_summary.json'), J('e3b/e3b_summary.json')
    st = sorted(k for k in A if k not in ('CA_fresh', 'pooled_11_states', 'neff'))
    fig, axs = plt.subplots(2, 1, figsize=(W, 3.9))
    for a, keys, src, labs, title in [(axs[0], st, A, st, '(a) Models from California in 11 states'),
                                      (axs[1], B['tasks'], B, [TASKS[t] for t in B['tasks']], '(b) Shifts defined by an input attribute')]:
        x = np.arange(len(keys))
        ci_bars(a, x - .19, [src[k]['gain_sw_g0.4'] for k in keys], W04, label='SW-accuracy, width 0.4')
        ci_bars(a, x + .19, [src[k]['gain_sw_g1.0'] for k in keys], W10, label='SW-accuracy, width 1.0', edge=MUTED)
        zero(a); a.set_xticks(x, labs); a.tick_params(axis='x', length=0); a.set_ylabel('gain over the\nno-shift level'); a.set_title(title)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=2, bbox_to_anchor=(.55, 1.0))
    fig.subplots_adjust(left=.12, right=.99, top=.86, bottom=.07, hspace=.5); save(fig, 'fig07_shift_tabular')


# ---------------------------------------------------------------- Fig. 8: class information
SCORES3 = [('SW 0.4', 'SW-accuracy, 0.4', W04, 'o'), ('class-aware SW 0.4', 'class-aware ($\\lambda$ = 0), 0.4', AWARE, 's'), ('balanced', 'balanced accuracy', BAL, 'D')]


def fig_class_info():
    C, D = J('e3c/e3c_summary.json')['per_set'], J('e3d/e3d_summary.json')['per_set']
    o1 = ['employment', 'hypertension', 'pubcov', 'readmission'] + sorted(s for s in C if s not in TASKS)
    l1 = [TASKS.get(s, s) for s in o1]
    o2 = [f'E1 d{d} · {s}' for s in ['cov50', 'cov100', 'label20', 'label80', 'concept'] for d in (2, 8)] + \
         ['pilot cancer · high_texture', 'pilot cancer · high_smoothness', 'pilot heart · hungarian', 'pilot heart · switzerland', 'pilot heart · va']
    nice = {'cov50': 'kinds half-way', 'cov100': 'kinds reversed', 'label20': 'class 1 20%', 'label80': 'class 1 80%', 'concept': 'label rule',
            'high_texture': 'rough', 'high_smoothness': 'smooth', 'hungarian': 'Hungary', 'switzerland': 'Switzerland', 'va': 'Long Beach VA'}
    l2 = []
    for s in o2:
        p, q = s.replace('E1 ', '').replace('pilot ', '').split(' · ')
        l2.append(f"{p.replace('d2', '2-D').replace('d8', '8-D')}, {nice[q]}")
    fig, axs = plt.subplots(2, 1, figsize=(W, 4.9))
    for a, order, labs, src, split, title in [(axs[0], o1, l1, C, 3.5, '(a) The 15 shifted sets: four attribute shifts and 11 states'),
                                              (axs[1], o2, l2, D, 9.5, '(b) 15 sets not used to choose the class-aware variant')]:
        x = np.arange(len(order))
        for k, (key, lab, c, mk) in enumerate(SCORES3):
            ci_dots(a, x + (k - 1) * .24, [src[s][key] for s in order], c, marker=mk, label=lab)
        zero(a); a.axvline(split, color=LINE, lw=.6, ls=(0, (3, 3))); a.set_xlim(-.6, len(order) - .4)
        a.set_xticks(x, labs, rotation=40, ha='right', rotation_mode='anchor', fontsize=7); a.tick_params(axis='x', length=0)
        a.set_ylabel('gain over the\nno-shift level' if a is axs[0] else 'extra signal\nbeyond accuracy'); a.set_title(title)
    axs[0].legend(loc='lower center', ncol=3, bbox_to_anchor=(.5, 1.12))
    fig.subplots_adjust(left=.12, right=.99, top=.9, bottom=.2, hspace=1.0); save(fig, 'fig08_class_info')


# ---------------------------------------------------------------- Fig. 9: image shift
def fig_shift_images():
    E, G = J('e3e/e3e_summary.json'), J('e3g/e3g_summary.json')
    sims = ['dinov2 0.4', 'dinov2 1.0', 'clip 0.4', 'clip 1.0']; XL = ['DINOv2\n0.4', 'DINOv2\n1.0', 'CLIP\n0.4', 'CLIP\n1.0']
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.4), sharey=True); x = np.arange(len(sims))
    for a, S, key, title in [(axs[0], E, 'gain_pooled', '(a) CIFAR-10.1 and 10.2'), (axs[1], G, 'gain_pooled', '(b) Waterbirds'),
                             (axs[2], G, 'gain_test_wg', '(c) Waterbirds, worst group')]:
        if S is G:
            b = G['- | balanced'][key]; a.axhspan(b[1], b[2], color=BAL, alpha=.15, lw=0); a.axhline(b[0], color=BAL, lw=.9, ls='--')
        for k, (l, lab, c) in enumerate(LAMS):
            ci_dots(a, x + (k - 1) * .22, [S[f'{s} | {l}'][key] for s in sims], c, label=lab)
        zero(a); a.set_xticks(x, XL, fontsize=7); a.tick_params(axis='x', length=0); a.set_title(title, fontsize=8)
    axs[0].set_ylabel('gain over the no-shift level')
    h = [Line2D([], [], color=c, marker='o', ls='', ms=3.6) for _, _, c in LAMS] + [Line2D([], [], color=BAL, ls='--', lw=.9)]
    fig.legend(h, ['SW-accuracy, $\\lambda$ = 1', '$\\lambda$ = 0.5', '$\\lambda$ = 0', 'balanced accuracy (95% CI band)'], loc='upper center', ncol=4,
               bbox_to_anchor=(.5, 1.0), handletextpad=.3, columnspacing=1.0)
    fig.subplots_adjust(left=.1, right=.99, top=.8, bottom=.15, wspace=.08); save(fig, 'fig09_shift_images')


if __name__ == '__main__':
    for f in [fig_shapes, fig_copies, fig_widths, fig_image_copies, fig_hardness, fig_synthetic, fig_shift_tabular, fig_class_info, fig_shift_images]:
        f(); print('saved', f.__name__)
