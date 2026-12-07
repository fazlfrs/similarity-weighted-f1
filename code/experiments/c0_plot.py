"""Paper figure: places a target model climbs under targeted padding (3 copies), ten tabular sets (C0, KB 2.29).
python3 c0_plot.py -> results/c0_copy/copies_tab.png"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sw_metrics as M
GREY, BLUE, ORANGE, INK, MUTED, LINE = '#8a929c', '#2a78d6', '#eb6834', '#15181d', '#6f7782', '#dde1e7'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': LINE, 'xtick.color': INK, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False})
df = pd.read_csv('results/c0_copy/c0_per_seed.csv'); t = df[(df.scenario == 'targeted') & (df.copies == 3)]
order = ['cancer', 'heart', 'diabetes', 'spambase', 'phoneme', 'magic', 'qsar-biodeg', 'kc1', 'ozone-level-8hr', 'blood-transfusion']
names = ['cancer', 'heart', 'diabetes', 'spambase', 'phoneme', 'MAGIC', 'qsar', 'kc1', 'ozone', 'blood']
fig, ax = plt.subplots(figsize=(10, 3.6))
for k, (col, lab, c, mk) in enumerate([('rankgain_acc', 'accuracy', GREY, 'o'), ('rankgain_sw_plain', 'SW-accuracy, width 0.4', ORANGE, 'D'),
                                       ('rankgain_sw_copy', 'SW-accuracy, copy width 0.02', BLUE, 's')]):
    for i, ds in enumerate(order):
        m, lo, hi = M.boot_ci(t[t.dataset == ds][col]); x = i + (k - 1) * .22
        ax.plot([x, x], [lo, hi], color=c, lw=2, solid_capstyle='round'); ax.plot(x, m, mk, color=c, ms=6, label=lab if i == 0 else None)
ax.axhline(0, color=MUTED, lw=1); ax.axvline(5.5, color=LINE, lw=1, ls=(0, (4, 4)))
ax.text(2.5, 1.0, 'design sets', transform=ax.get_xaxis_transform(), ha='center', va='bottom', color=MUTED, fontsize=9)
ax.text(7.5, 1.0, 'further sets', transform=ax.get_xaxis_transform(), ha='center', va='bottom', color=MUTED, fontsize=9)
ax.set_xticks(range(len(order)), names); ax.tick_params(axis='x', length=0)
ax.set_ylabel('places the target climbs'); ax.legend(frameon=False, fontsize=8.5, loc='upper right', ncol=3, bbox_to_anchor=(1, 1.22))
fig.tight_layout(); fig.savefig('results/c0_copy/copies_tab.png', dpi=180)
