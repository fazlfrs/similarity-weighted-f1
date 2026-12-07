"""Figure for E1: python3 e1_plot.py OUTDIR  -> OUTDIR/e1_figure.png"""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = sys.argv[1]
S = json.load(open(os.path.join(out, 'e1_summary.json'))); X = json.load(open(os.path.join(out, 'e1_explore.json')))
BLUE, ORANGE, AQUA, INK, MUTED, LINE = '#2a78d6', '#eb6834', '#1baf7a', '#15181d', '#6f7782', '#dde1e7'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': LINE, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11, 'axes.titleweight': 'bold'})
SH = ['none', 'cov50', 'cov100', 'label20', 'label80', 'concept']
LAB = ['no shift', 'kinds\nhalf-way', 'kinds\nreversed', 'class 1\n20%', 'class 1\n80%', 'concept']
fig, ax = plt.subplots(2, 2, figsize=(12, 8.8))

# (a): extra signal at the width fixed in advance
a = ax[0, 0]; x = np.arange(len(SH))
for k, (d, c) in enumerate([(2, BLUE), (8, ORANGE)]):
    v = np.array([S[f'd{d}_{s}']['prho_sw'] for s in SH])
    a.bar(x + (k - .5) * .36, v[:, 0], .34, color=c, label=f'{d}-D worlds', zorder=2)
    a.errorbar(x + (k - .5) * .36, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='none', ecolor=INK, lw=1, capsize=2, zorder=3)
a.axhline(0, color=MUTED, lw=1); a.set_xticks(x, LAB); a.set_ylabel('extra signal beyond accuracy\n(partial Spearman)')
a.set_title('(a) SW-accuracy at the width fixed in advance (1 × median)', loc='left'); a.legend(frameon=False, loc='upper right')

# B: who was right
a = ax[0, 1]
for k, (d, c) in enumerate([(2, BLUE), (8, ORANGE)]):
    v = [100 * S[f'd{d}_{s}']['sw_right_share'] for s in SH]
    a.bar(x + (k - .5) * .36, v, .34, color=c, zorder=2)
a.axhline(50, color=MUTED, lw=1, ls='--'); a.text(5.45, 51, 'coin flip', color=MUTED, ha='right', fontsize=9)
a.set_ylim(0, 100); a.set_xticks(x, LAB); a.set_ylabel('% of disagreements where\nSW-accuracy was right')
a.set_title('(b) When SW and accuracy disagree, who is right?', loc='left')

# C: gain over the no-shift level, by width (8-D and 2-D, covariate vs other)
a = ax[1, 0]; m = np.array(X['mults'])
for s, c, ls in [('cov100', BLUE, '-'), ('label80', ORANGE, '-'), ('concept', AQUA, '-')]:
    for d, sty in [(8, '-'), (2, ':')]:
        v = np.array(X['gain_over_null'][f'd{d}_{s}'])
        a.plot(m, v[:, 0], sty, color=c, lw=2, label=f'{ {"cov100": "kinds reversed", "label80": "class 1 80%", "concept": "concept"}[s]} · {d}-D')
a.axhline(0, color=MUTED, lw=1); a.axvline(1.0, color=MUTED, lw=1, ls='--'); a.text(1.08, .32, 'fixed in advance', color=MUTED, fontsize=9)
a.set_xscale('log'); a.set_xlabel('width (× median distance)'); a.set_ylabel('extra signal minus no-shift level')
a.set_title('(c) Gain over the no-shift level, by width (exploratory)', loc='left'); a.set_ylim(-0.32, 0.36); a.legend(frameon=False, fontsize=8, ncol=3, loc='upper center', bbox_to_anchor=(.5, -.16))

# D: redundancy
a = ax[1, 1]; W = [0.05, 0.1, 0.2, 0.4, 1.0]
for d, c in [(2, BLUE), (8, ORANGE)]:
    r = X['redundancy_by_width'][f'd{d}']
    a.plot(W, [r[f'm{w}']['tau_sw'][0] for w in W], 'o-', color=c, lw=2, label=f'SW-accuracy · {d}-D')
    a.axhline(r['tau_acc'][0], color=c, ls='--', lw=1.5, label=f'accuracy · {d}-D')
a.set_xscale('log'); a.set_ylim(.6, 1.02); a.set_xlabel('width (× median distance)')
a.set_ylabel('ranking kept after adding copies\n(Kendall τ, clean vs padded test)')
a.set_title('(d) 3× near-copies of the common kind (exploratory)', loc='left'); a.legend(frameon=False, fontsize=8, loc='lower left')
fig.tight_layout(); fig.savefig(os.path.join(out, 'e1_figure.png'), dpi=160)
