"""Figure for E2c: python3 e2c_plot.py -> results/e2c/e2c_figure.png"""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
S = json.load(open('results/e2c/e2c_summary.json'))
BLUE, PURPLE, AQUA, ORANGE, INK, MUTED, LINE = '#2a78d6', '#7c4dce', '#1baf7a', '#eb6834', '#15181d', '#6f7782', '#dde1e7'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': LINE, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11, 'axes.titleweight': 'bold'})
sims = ['dinov2 0.4', 'dinov2 0.2', 'clip 0.4', 'clip 0.2']
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.3), sharey=True)
for ax, key, title in zip(axs, ['targeted_x1', 'targeted_x3'], ['1 near-copy each', '3 near-copies each']):
    x = np.arange(len(sims)); a = S[key]['acc']['rankgain']
    ax.axhspan(a[1], a[2], color=ORANGE, alpha=.15, lw=0); ax.axhline(a[0], color=ORANGE, lw=1, ls='--', label='accuracy')
    for k, (l, c, name) in enumerate([('plain', BLUE, 'plain (λ=1)'), ('combined', PURPLE, 'combined (λ=0.5)'), ('class-aware', AQUA, 'class-aware (λ=0)')]):
        v = np.array([S[key][f'{s} | {l}']['rankgain'] for s in sims])
        ax.errorbar(x + (k - 1) * .2, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='o', color=c, ms=5, lw=1, capsize=0, label=name)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(x, ['DINOv2\nσ 0.4 (paper rule)', 'DINOv2\nσ 0.2', 'CLIP\nσ 0.4', 'CLIP\nσ 0.2'], fontsize=8.5); ax.set_title(title, loc='left')
axs[0].set_ylabel('places the copied-for model climbs'); axs[1].legend(frameon=False, fontsize=8, loc='upper right')
fig.suptitle('E2c · Near-copies of CIFAR-10 test images that one model answers correctly, 34 models, 20 seeds', x=.01, ha='left', fontweight='bold')
fig.tight_layout(); fig.savefig('results/e2c/e2c_figure.png', dpi=160)
