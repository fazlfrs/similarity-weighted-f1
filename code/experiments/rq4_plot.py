"""Merged RQ4 figures from saved summaries (E3a, E3b, E3c, E3d, E3e, E3g).
python3 rq4_plot.py OUTDIR -> OUTDIR/rq4_tabular.png, OUTDIR/rq4_images.png"""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'); OUT = sys.argv[1] if len(sys.argv) > 1 else R
BLUE, ORANGE, AQUA, PURPLE, INK, MUTED, LINE = '#2a78d6', '#eb6834', '#1baf7a', '#7c4dce', '#15181d', '#6f7782', '#dde1e7'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': LINE, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11, 'axes.titleweight': 'bold'})
J = lambda p: json.load(open(os.path.join(R, p)))


def bars(a, x, series):
    for k, (v, lab, c) in enumerate(series):
        v = np.array(v); off = (k - (len(series) - 1) / 2) * .27
        a.bar(x + off, v[:, 0], .25, color=c, label=lab, zorder=2)
        a.errorbar(x + off, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='none', ecolor=INK, lw=.8, capsize=1.5, zorder=3)
    a.axhline(0, color=MUTED, lw=1)


def dots(a, x, series, w=.2):
    for k, (v, lab, c) in enumerate(series):
        v = np.array(v); off = (k - (len(series) - 1) / 2) * w
        a.errorbar(x + off, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='o', color=c, ms=5, lw=1, capsize=0, label=lab)
    a.axhline(0, color=MUTED, lw=1)


# ---------- tabular: states, attribute shifts, 15 sets, sets not used for choosing ----------
A, B, C, D = J('e3/e3_summary.json'), J('e3b/e3b_summary.json'), J('e3c/e3c_summary.json')['per_set'], J('e3d/e3d_summary.json')['per_set']
fig = plt.figure(figsize=(13.5, 13.2)); gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], height_ratios=[1, 1, 1.05])
a = fig.add_subplot(gs[0, 0]); st = sorted([k for k in A if k not in ('CA_fresh', 'pooled_11_states', 'neff')]); x = np.arange(len(st))
bars(a, x, [([A[s]['gain_sw_g0.4'] for s in st], 'width 0.4', BLUE), ([A[s]['gain_sw_g1.0'] for s in st], 'width 1.0', ORANGE)])
a.set_xticks(x, st); a.set_ylabel('gain over the no-shift level'); a.set_title('(a) California to 11 states', loc='left'); a.legend(frameon=False, fontsize=8, loc='lower left')
a = fig.add_subplot(gs[0, 1]); T = B['tasks']; x = np.arange(len(T))
NAMES = {'pubcov': 'public\ncoverage', 'employment': 'employ-\nment', 'readmission': 'readmis-\nsion', 'hypertension': 'hyper-\ntension'}
bars(a, x, [([B[t]['gain_sw_g0.4'] for t in T], 'SW-accuracy, 0.4', BLUE), ([B[t]['gain_sw_g1.0'] for t in T], 'SW-accuracy, 1.0', ORANGE), ([B[t]['gain_swf1_g0.4'] for t in T], 'SW-F1 vs F1, 0.4', AQUA)])
a.set_xticks(x, [NAMES[t] for t in T]); a.set_title('(b) Shifts defined by an input attribute', loc='left'); a.legend(frameon=False, fontsize=8, loc='lower right')
a = fig.add_subplot(gs[1, :]); order = ['employment', 'hypertension', 'pubcov', 'readmission'] + sorted(s for s in C if s not in NAMES); x = np.arange(len(order))
dots(a, x, [([C[s][l] for s in order], lab, c) for l, lab, c in [('SW 0.4', 'SW-accuracy, 0.4', BLUE), ('class-aware SW 0.4', 'class-aware ($\\lambda$=0), 0.4', AQUA), ('balanced', 'balanced accuracy', ORANGE)]], w=.22)
a.axvline(3.5, color=LINE, lw=1); a.set_ylim(-1.1, 1.3)
a.text(1.5, 1.18, 'attribute shifts', ha='center', color=MUTED); a.text(9, 1.18, 'ACS states', ha='center', color=MUTED)
a.set_xticks(x, [NAMES.get(s, s) for s in order]); a.set_ylabel('gain over the no-shift level'); a.set_title('(c) Each score on the 15 shifted sets', loc='left')
a.legend(frameon=False, fontsize=8, ncol=3, loc='lower left')
a = fig.add_subplot(gs[2, :])
o2 = [f'E1 d{d} · {s}' for s in ['cov50', 'cov100', 'label20', 'label80', 'concept'] for d in (2, 8)] + \
     ['pilot cancer · high_texture', 'pilot cancer · high_smoothness', 'pilot heart · hungarian', 'pilot heart · switzerland', 'pilot heart · va']
rn = {'cov50': 'kinds ½', 'cov100': 'kinds rev.', 'label20': 'class 1 20%', 'label80': 'class 1 80%', 'high_texture': 'rough', 'high_smoothness': 'smooth', 'hungarian': 'Hungary', 'switzerland': 'Switz.', 'va': 'VA'}
lab = []
for s in o2:
    p, q = s.replace('E1 ', '').replace('pilot ', '').split(' · '); lab.append(f'{p}\n{rn.get(q, q)}')
x = np.arange(len(o2))
dots(a, x, [([D[s]['SW 0.4'] for s in o2], 'SW-accuracy, 0.4', BLUE), ([D[s]['class-aware SW 0.4'] for s in o2], 'class-aware ($\\lambda$=0), 0.4', AQUA), ([D[s]['balanced'] for s in o2], 'balanced accuracy', ORANGE)], w=.22)
a.axvline(9.5, color=LINE, lw=1); a.set_ylim(-.52, .72)
a.text(4.5, .63, 'synthetic worlds', ha='center', color=MUTED); a.text(12, .63, 'tabular pilots', ha='center', color=MUTED)
a.set_xticks(x, lab, fontsize=8.5); a.set_ylabel('extra signal beyond accuracy'); a.set_title('(d) Class-aware variant on 15 sets not used to choose it', loc='left')
a.legend(frameon=False, fontsize=8, ncol=3, loc='lower left')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'rq4_tabular.png'), dpi=160); plt.close(fig)

# ---------- images: CIFAR-10.1/10.2 pooled, Waterbirds shifted and worst group ----------
E, G = J('e3e/e3e_summary.json'), J('e3g/e3g_summary.json')
sims = ['dinov2 0.4', 'dinov2 1.0', 'clip 0.4', 'clip 1.0']; XL = ['DINOv2\n0.4', 'DINOv2\n1.0', 'CLIP\n0.4', 'CLIP\n1.0']
V = [('plain', 'plain ($\\lambda$=1)', BLUE), ('combined', '$\\lambda$=0.5', PURPLE), ('class-aware', 'class-aware ($\\lambda$=0)', AQUA)]
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True); x = np.arange(len(sims))
for a, S, key, title in [(axs[0], E, 'gain_pooled', '(a) CIFAR-10 to CIFAR-10.1 and 10.2'), (axs[1], G, 'gain_pooled', '(b) Waterbirds, shifted accuracy'), (axs[2], G, 'gain_test_wg', '(c) Waterbirds, worst group')]:
    dots(a, x, [([S[f'{s} | {l}'][key] for s in sims], lab, c) for l, lab, c in V])
    if S is G:
        b = G['- | balanced'][key]; a.axhspan(b[1], b[2], color=ORANGE, alpha=.15, lw=0); a.axhline(b[0], color=ORANGE, lw=1, ls='--', label='balanced accuracy')
    a.set_xticks(x, XL, fontsize=9); a.set_title(title, loc='left')
axs[0].set_ylabel('gain over the no-shift level'); axs[0].legend(frameon=False, fontsize=8, loc='lower left'); axs[2].legend(frameon=False, fontsize=8, loc='lower right')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'rq4_images.png'), dpi=160); plt.close(fig)
print('saved', OUT)
