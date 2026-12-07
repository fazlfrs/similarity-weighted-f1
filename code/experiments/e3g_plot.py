"""Figure for E3g: python3 e3g_plot.py -> results/e3g/e3g_figure.png"""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
S = json.load(open('results/e3g/e3g_summary.json'))
BLUE, PURPLE, AQUA, ORANGE, INK, MUTED, LINE = '#2a78d6', '#7c4dce', '#1baf7a', '#eb6834', '#15181d', '#6f7782', '#dde1e7'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': LINE, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11, 'axes.titleweight': 'bold'})
sims = ['dinov2 0.4', 'dinov2 1.0', 'clip 0.4', 'clip 1.0']
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.3), sharey=True)
for ax, key, title in zip(axs, ['gain_pooled', 'gain_test_wg'], ['shifted accuracy (val + test)', 'worst-group accuracy (test)']):
    x = np.arange(len(sims))
    for k, (l, c, name) in enumerate([('plain', BLUE, 'plain (λ=1)'), ('combined', PURPLE, 'combined (λ=0.5)'), ('class-aware', AQUA, 'class-aware (λ=0)')]):
        v = np.array([S[f'{s} | {l}'][key] for s in sims])
        ax.errorbar(x + (k - 1) * .2, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='o', color=c, ms=5, lw=1, capsize=0, label=name)
    b = S['- | balanced'][key]
    ax.axhspan(b[1], b[2], color=ORANGE, alpha=.15, lw=0); ax.axhline(b[0], color=ORANGE, lw=1, ls='--', label='balanced accuracy')
    ax.axhline(0, color=MUTED, lw=1); ax.axvspan(-.45, .45, color=LINE, alpha=.35, lw=0)
    ax.set_xticks(x, ['DINOv2\nσ 0.4 (primary)', 'DINOv2\nσ 1.0', 'CLIP\nσ 0.4', 'CLIP\nσ 1.0'], fontsize=8.5); ax.set_title(title, loc='left')
axs[0].set_ylabel('gain over fresh-ID level'); axs[1].legend(frameon=False, fontsize=8, loc='lower right')
fig.suptitle('E3g · Waterbirds, 33 models, 20 seeds', x=.01, ha='left', fontweight='bold')
fig.tight_layout(); fig.savefig('results/e3g/e3g_figure.png', dpi=160)
