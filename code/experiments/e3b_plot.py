"""Figure for E3b (+ E3a comparison): python3 e3b_plot.py RESULTS_DIR -> RESULTS_DIR/e3b/e3b_figure.png"""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = sys.argv[1]
BLUE, ORANGE, AQUA, INK, MUTED, LINE = '#2a78d6', '#eb6834', '#1baf7a', '#15181d', '#6f7782', '#dde1e7'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': LINE, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11, 'axes.titleweight': 'bold'})
B = json.load(open(os.path.join(R, 'e3b', 'e3b_summary.json'))); A = json.load(open(os.path.join(R, 'e3', 'e3_summary.json')))
T = B['tasks']; NAMES = {'pubcov': 'public coverage\n(disability)', 'employment': 'employment\n(education)', 'readmission': 'readmission\n(ER admission)', 'hypertension': 'hypertension\n(BMI)'}
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={'width_ratios': [1.15, 1]})
a = ax[0]; x = np.arange(len(T))
for k, (key, lab, c) in enumerate([('gain_sw_g0.4', 'SW-accuracy, width 0.4', BLUE), ('gain_sw_g1.0', 'SW-accuracy, width 1.0', ORANGE), ('gain_swf1_g0.4', 'SW-F1 vs F1, width 0.4', AQUA)]):
    v = np.array([B[t][key] for t in T])
    a.bar(x + (k - 1) * .27, v[:, 0], .25, color=c, label=lab, zorder=2)
    a.errorbar(x + (k - 1) * .27, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='none', ecolor=INK, lw=.8, capsize=1.5, zorder=3)
a.axhline(0, color=MUTED, lw=1); a.set_xticks(x, [NAMES[t] for t in T]); a.set_ylabel('extra signal minus\nno-shift (fresh ID) level')
a.set_title('A · Covariate shifts defined by an input attribute', loc='left'); a.legend(frameon=False, fontsize=8, loc='upper left')
a = ax[1]
st = [k for k in A if k not in ('CA_fresh', 'pooled_11_states', 'neff')]
sets = [('ACS states (E3a)', [A[s]['prho_sw_g0.4'][0] for s in st], [A[s]['prho_bal'][0] for s in st]),
        ('attribute shifts (E3b)', [B[t]['prho_sw_g0.4'][0] for t in T], [B[t]['prho_bal'][0] for t in T])]
rng = np.random.default_rng(0)
for i, (lab, sw, bal) in enumerate(sets):
    a.scatter(np.full(len(sw), i * 2.6) + rng.uniform(-.25, .25, len(sw)), sw, s=36, color=BLUE, edgecolor='white', zorder=3, label='SW-accuracy (0.4)' if i == 0 else None)
    a.scatter(np.full(len(bal), i * 2.6 + 1) + rng.uniform(-.25, .25, len(bal)), bal, s=36, color=ORANGE, edgecolor='white', zorder=3, label='balanced accuracy' if i == 0 else None)
a.axhline(0, color=MUTED, lw=1); a.set_xticks([.5, 3.1], [s[0] for s in sets]); a.set_ylim(-.85, 1)
a.set_ylabel('extra signal beyond accuracy\non the shifted set (partial Spearman)')
a.set_title('B · All 15 shifted sets: how far each score swings', loc='left'); a.legend(frameon=False, fontsize=8, loc='upper left')
fig.tight_layout(); fig.savefig(os.path.join(R, 'e3b', 'e3b_figure.png'), dpi=160)
