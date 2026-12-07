"""Figure for E2 and E3a: python3 e23_plot.py RESULTS_DIR -> RESULTS_DIR/e2/e2_figure.png, RESULTS_DIR/e3/e3_figure.png"""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = sys.argv[1]
BLUE, ORANGE, AQUA, INK, MUTED, LINE = '#2a78d6', '#eb6834', '#1baf7a', '#15181d', '#6f7782', '#dde1e7'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': LINE, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11, 'axes.titleweight': 'bold'})

# ---------------- E2
S = json.load(open(os.path.join(R, 'e2', 'e2_summary.json')))
DS = ['cancer', 'heart', 'diabetes', 'spambase', 'phoneme', 'magic']
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
a = ax[0]; x = np.arange(len(DS))
for k, (key, lab, c) in enumerate([('acc', 'accuracy', MUTED), ('sw_g0.4', 'SW-accuracy (0.4)', BLUE), ('f1', 'F1', '#b9bfc8'), ('swf1_g0.4', 'SW-F1 (0.4)', ORANGE)]):
    v = np.array([S[f'{d}_targeted_x3'][key]['rankgain'] for d in DS])
    a.bar(x + (k - 1.5) * .2, v[:, 0], .19, color=c, label=lab, zorder=2)
    a.errorbar(x + (k - 1.5) * .2, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='none', ecolor=INK, lw=.8, capsize=1.5, zorder=3)
a.set_xticks(x, DS); a.set_ylabel('places the target model climbs')
a.set_title('A · Padding with copies of items one model gets right (3×)', loc='left'); a.legend(frameon=False, fontsize=8, ncol=2)
a = ax[1]; SC = ['dense_x1', 'dense_x3', 'random_x1', 'random_x3', 'targeted_x1', 'targeted_x3']
LAB = ['typical\n1×', 'typical\n3×', 'random\n1×', 'random\n3×', 'targeted\n1×', 'targeted\n3×']
x = np.arange(len(SC))
for k, (w, lab, c) in enumerate([('g0.4', 'width 0.4', BLUE), ('g1.0', 'width 1.0', ORANGE), ('knn7', 'nearest-neighbour width', AQUA)]):
    v = np.array([S[f'pooled_{s}'][f'diff_tau_sw_{w}'] for s in SC])
    a.bar(x + (k - 1) * .27, v[:, 0], .25, color=c, label=lab, zorder=2)
    a.errorbar(x + (k - 1) * .27, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='none', ecolor=INK, lw=.8, capsize=1.5, zorder=3)
a.axhline(0, color=MUTED, lw=1); a.set_xticks(x, LAB)
a.set_ylabel('ranking stability vs accuracy\n(Kendall τ, SW minus accuracy)')
a.set_title('B · Ranking kept after padding, all six datasets', loc='left'); a.legend(frameon=False, fontsize=8, loc='lower left')
fig.tight_layout(); fig.savefig(os.path.join(R, 'e2', 'e2_figure.png'), dpi=160)

# ---------------- E3
S = json.load(open(os.path.join(R, 'e3', 'e3_summary.json')))
ST = ['TX', 'NY', 'FL', 'IL', 'PA', 'OH', 'WA', 'GA', 'MS', 'SD', 'PR']
ca = S['CA_fresh']['pos_rate']
ST = sorted(ST, key=lambda s: abs(S[s]['pos_rate'] - ca))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4)); x = np.arange(len(ST))
lab = [f"{s}\n{S[s]['pos_rate']:.0%}" for s in ST]
a = ax[0]
for k, (w, l, c) in enumerate([('g0.4', 'width 0.4 (primary)', BLUE), ('g1.0', 'width 1.0', ORANGE)]):
    v = np.array([S[s][f'gain_sw_{w}'] for s in ST])
    a.bar(x + (k - .5) * .38, v[:, 0], .36, color=c, label=l, zorder=2)
    a.errorbar(x + (k - .5) * .38, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='none', ecolor=INK, lw=.8, capsize=1.5, zorder=3)
a.axhline(0, color=MUTED, lw=1); a.set_xticks(x, lab); a.set_xlabel('state · share earning > $50k (CA: %d%%), ordered by distance from CA' % round(100 * ca))
a.set_ylabel('extra signal minus the\nno-shift (fresh CA) level'); a.set_title('C · Models from California, checked in 11 states', loc='left'); a.legend(frameon=False, fontsize=8)
a = ax[1]
a.bar(x, [100 * S[s]['right_share_g0.4'] for s in ST], .6, color=BLUE, zorder=2)
a.axhline(100 * S['CA_fresh']['right_share_g0.4'], color=INK, ls='--', lw=1.2, label='no-shift level (fresh CA)')
a.legend(frameon=False, fontsize=8, loc='upper left')
a.axhline(50, color=LINE, lw=1)
a.set_ylim(0, 100); a.set_xticks(x, lab); a.set_ylabel('% of disagreements where\nSW-accuracy was right')
a.set_title('D · Who was right, per state (width 0.4)', loc='left')
fig.tight_layout(); fig.savefig(os.path.join(R, 'e3', 'e3_figure.png'), dpi=160)
