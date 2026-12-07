"""Paper figure for the easy/hard extension (SW-H): design-stage data vs independent tests.
Numbers from results/h3, h4, h2_img, h5_tab, h5_celeba, n1_dups (knowledgebase.md 2.24-2.28). python3 h_plot.py -> results/h_plot/hardness.png"""
import json, os, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
GREY, BLUE, INK, MUTED, LINE = '#8a929c', '#2a78d6', '#15181d', '#6f7782', '#dde1e7'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': LINE, 'xtick.color': MUTED, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False})
h4 = json.load(open('results/h4/h4_summary.json'))['variants']['RB']
h5 = json.load(open('results/h5_tab/h5_tab_summary.json')); ce = json.load(open('results/h5_celeba/h5_celeba_summary.json'))
n1 = json.load(open('results/n1_dups/n1_summary.json'))
rows = [  # label, design (or None), independent
    ('Close model pairs, tabular\n(agreement on hard items, vs accuracy)', h4['S2_diff_tab'], h5['I5']['swh_minus_acc']),
    ('Close model pairs, images\n(Waterbirds / CelebA)', [h4['S2_diff_wb']] * 3, ce['S2']['swh_minus_acc']),
    ('Spurious-correlation shift,\nshifted accuracy (Waterbirds / CelebA)', h4['wb_gain_pooled'], ce['dinov2 SW-H']['gain_test']),
    ('Spurious-correlation shift,\nworst group (Waterbirds / CelebA)', h4['wb_gain_wg'], ce['dinov2 SW-H']['gain_test_wg']),
    ('Ranking of models on new cases\n(kc1, blood-transfusion)', None, n1['pooled']['SW-H']['novel'])]
fig, ax = plt.subplots(figsize=(7.5, 3.9))
for i, (lab, d, t) in enumerate(rows):
    y = len(rows) - 1 - i
    for v, dy, c, mk, fc in [(d, .14, GREY, 'o', 'white'), (t, -.14, BLUE, 's', BLUE)]:
        if v is None: continue
        ax.plot([v[1], v[2]], [y + dy] * 2, color=c, lw=2, solid_capstyle='round')
        ax.plot(v[0], y + dy, mk, ms=7, mfc=fc, mec=c, mew=2)
ax.axvline(0, color=MUTED, lw=1)
ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=8.5)
ax.set_xlabel('advantage of SW-H over accuracy (95% CI over 20 seeds)', color=INK); ax.tick_params(axis='y', length=0)
ax.plot([], [], 'o', mfc='white', mec=GREY, mew=2, label='data used while designing SW-H')
ax.plot([], [], 's', color=BLUE, label='independent test (new data)')
ax.legend(frameon=False, fontsize=8.5, loc='lower left', bbox_to_anchor=(0, 1), ncol=2)
fig.tight_layout(); os.makedirs('results/h_plot', exist_ok=True); fig.savefig('results/h_plot/hardness.png', dpi=180)
for r in rows: print(r[0].replace('\n', ' '), r[1], r[2])
