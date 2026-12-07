"""Figure for E3d: python3 e3d_plot.py -> results/e3d/e3d_figure.png"""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
S = json.load(open('results/e3d/e3d_summary.json'))['per_set']
BLUE, ORANGE, AQUA, INK, MUTED, LINE = '#2a78d6', '#eb6834', '#1baf7a', '#15181d', '#6f7782', '#dde1e7'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': LINE, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11, 'axes.titleweight': 'bold'})
order = [f'E1 d{d} · {s}' for s in ['cov50', 'cov100', 'label20', 'label80', 'concept'] for d in (2, 8)] + \
        ['pilot cancer · high_texture', 'pilot cancer · high_smoothness', 'pilot heart · hungarian', 'pilot heart · switzerland', 'pilot heart · va']
lab = [o.replace('E1 ', '').replace('pilot ', '').replace(' · ', '\n').replace('cov50', 'kinds ½').replace('cov100', 'kinds rev.').replace('label20', 'class1 20%').replace('label80', 'class1 80%').replace('high_texture', 'rough').replace('high_smoothness', 'smooth').replace('hungarian', 'Hungary').replace('switzerland', 'Switz.').replace('va', 'VA') for o in order]
fig, ax = plt.subplots(figsize=(13.5, 4.8)); x = np.arange(len(order))
for k, (l, c) in enumerate([('SW 0.4', BLUE), ('class-aware SW 0.4', AQUA), ('balanced', ORANGE)]):
    v = np.array([S[o][l] for o in order])
    ax.errorbar(x + (k - 1) * .22, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='o', color=c, ms=5, lw=1, capsize=0, label=l)
ax.axhline(0, color=MUTED, lw=1); ax.axvline(9.5, color=LINE, lw=1)
ax.text(4.5, .62, 'synthetic worlds (gain over no-shift level)', ha='center', color=MUTED); ax.text(12, .62, 'tabular pilots (extra signal)', ha='center', color=MUTED)
ax.set_ylim(-.45, .7); ax.set_xticks(x, lab, fontsize=8.5); ax.set_ylabel('extra signal beyond accuracy')
ax.set_title('E3d · Class-aware SW on 15 shifted sets it was not chosen on', loc='left'); ax.legend(frameon=False, fontsize=8, ncol=3, loc='lower left')
fig.tight_layout(); fig.savefig('results/e3d/e3d_figure.png', dpi=160)
