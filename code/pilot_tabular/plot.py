"""Figure: partial Spearman of SW-acc with OOD accuracy (given ID accuracy) across kernel widths. Usage: python3 plot.py"""
import json, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
c = pd.read_csv('results/curves.csv'); ex = json.load(open('results/explore.json'))
cols = {'hungarian': '#2a78d6', 'va': '#eb6834', 'switzerland': '#1baf7a', 'high_texture': '#2a78d6', 'high_smoothness': '#eb6834'}
lab = {'hungarian': 'Hungary (τ selection)', 'va': 'VA Long Beach (test)', 'switzerland': 'Switzerland (test)',
       'high_texture': 'high texture (τ selection)', 'high_smoothness': 'high smoothness (test)'}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, ds, title in [(axs[0], 'heart', 'Heart disease: train Cleveland, natural hospital shift'), (axs[1], 'cancer', 'Breast cancer: induced covariate shift')]:
    for k, g in c[c.dataset == ds].groupby('ood'):
        ax.plot(g.mult, g.prho, color=cols[k], lw=2, label=lab[k])
        ax.axhline(ex[ds][k]['prho_bal'][0], color=cols[k], lw=1, ls=':')
    ax.axhline(0, color='#888', lw=.8); ax.axvline(0.9487, color='#444', lw=.8, ls='--')
    ax.set_xscale('log'); ax.set_title(title, fontsize=10, loc='left'); ax.set_xlabel('kernel width (× median pairwise distance)')
    ax.legend(fontsize=8, frameon=False, loc=(0.55, 0.42) if ds == 'heart' else 'upper left')
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
axs[0].set_ylabel('partial Spearman with OOD acc\n(given ID accuracy)')
fig.text(.01, -.02, 'Solid: SW-accuracy. Dotted: balanced accuracy. Dashed line: width selected on the selection set. 20 repeats, 48 models each.', fontsize=8, color='#555')
fig.tight_layout(); fig.savefig('results/prho_vs_width.png', dpi=160, bbox_inches='tight')
