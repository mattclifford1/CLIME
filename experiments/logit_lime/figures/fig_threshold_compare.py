'''
Two points of one logistic regression compared at two decision thresholds
(-> figs/fig_threshold_compare.pdf).

usage:  python figures/fig_threshold_compare.py
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import paths, gradients, threshold, toy
from common.style import *

import json
import warnings
import numpy as np
from scipy.special import expit, logit
import clime

warnings.filterwarnings('ignore')

QUERIES = {'A': 2, 'B': 12}          # a confident negative and a confident positive
THRESHOLDS = (0.5, 0.01)
STYLES = {0.5: '-', 0.01: (0, (1, 1.4))}
SWEEP = expit(-np.linspace(-4.6, 6.9, 24))   # thresholds from 0.99 to 0.001
SURROGATES = {'standard': ('bLIMEy (normal)', BLUE, 'standard LIME', 'probability per sd'),
              'logit': ('bLIMEy (logit)', ORANGE, 'Logit-LIME', 'log-odds per sd')}
HALF = 3.6


def explain(box, q):
    return {label: np.asarray(clime.explainer.AVAILABLE_EXPLAINERS[name](
                box, query_point=q, train_data=train, test_data=test).get_explanation(), dtype=float)
            for label, (name, *_) in SURROGATES.items()}


clf, train, test, qs = toy.build(**toy.LINEAR)
points = {name: qs[i] for name, i in QUERIES.items()}
truth = gradients.grad_logit(clf, toy.LINEAR['model'], points['A'])[0]
boxes = {t: threshold.at_threshold(clf, t) for t in THRESHOLDS}
fits = {t: {name: explain(boxes[t], q) for name, q in points.items()} for t in THRESHOLDS}
f_q = {name: float(clf.predict_proba(q[None, :])[0, 1]) for name, q in points.items()}
swept = [{name: explain(threshold.at_threshold(clf, t), q) for name, q in points.items()}
         for t in SWEEP]
ratio = {label: np.array([s['A'][label][0]/s['B'][label][0] for s in swept]) for label in SURROGATES}
equal = float(expit(np.interp(0, np.log(ratio['standard']), logit(SWEEP))))

fig = plt.figure(figsize=(7.4, 3.2))
spec = fig.add_gridspec(2, 3, width_ratios=[1, 1.8, 1])

ax = fig.add_subplot(spec[:, 0])
X, y = np.asarray(test['X']), np.asarray(test['y'])
gx, gy = np.meshgrid(np.linspace(-HALF, HALF, 300), np.linspace(-HALF, HALF, 300))
grid = np.column_stack([gx.ravel(), gy.ravel()])
for cls, marker, face in ((0, 'o', 'white'), (1, 's', MUTED)):
    ax.scatter(X[y == cls, 0], X[y == cls, 1], s=5, marker=marker, facecolor=face,
               edgecolor=MUTED, linewidth=0.4, zorder=1)
for t in THRESHOLDS:
    ax.contour(gx, gy, boxes[t].log_odds(grid).reshape(gx.shape), levels=[0], colors=[INK],
               linewidths=1.3, linestyles=[STYLES[t]], zorder=3)
for name, q in points.items():
    ax.scatter([q[0]], [q[1]], s=30, facecolor=AQUA, edgecolor=INK, linewidth=0.8, zorder=6)
    ax.annotate(f'{name}\n$f = {f_q[name]:.3f}$', xy=q, xytext=(0, -9), textcoords='offset points',
                fontsize=6.6, color=INK, ha='center', va='top', zorder=7,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.0))
ax.set_xlim(-HALF, HALF)
ax.set_ylim(-HALF, HALF)
ax.set_aspect('equal')
ax.grid(False)
ax.set_xlabel('$x_0$', fontsize=8)
ax.set_ylabel('$x_1$', fontsize=8)
ax.legend(handles=[plt.Line2D([], [], color=INK, lw=1.3, ls=STYLES[t], label=f'boundary at {t}')
                   for t in THRESHOLDS], loc='upper center', bbox_to_anchor=(0.5, -0.24),
          fontsize=6.4, handlelength=1.8)
ax.set_title('(a) two points, one model', fontsize=8.5)

BARS = np.array([0, 1.15])
at = {(t, name): 2.9*i + 6.4*j for j, t in enumerate(THRESHOLDS) for i, name in enumerate(points)}
for row, (label, (_, colour, title, unit)) in enumerate(SURROGATES.items()):
    ax = fig.add_subplot(spec[row, 1])
    first = {t: max(points, key=lambda name: fits[t][name][label][0]) for t in THRESHOLDS}
    for (t, name), x in at.items():
        coef = fits[t][name][label]
        ax.bar(x + BARS, coef, 0.9, color=colour, zorder=3)[1].set_alpha(0.45)
        for j, value in enumerate(coef):
            bold = label == 'standard' and j == 0 and first[t] == name
            ax.annotate(f'{value:.3f}' if label == 'standard' else f'{value:.2f}',
                        xy=(x + BARS[j] + (0 if label == 'logit' else 0.5 - j),
                            max(value, truth[j]) if label == 'logit' else value),
                        xytext=(0, 2), textcoords='offset points', fontsize=6.2, color=colour,
                        ha='center' if label == 'logit' else ('right', 'left')[j],
                        fontweight='bold' if bold else 'normal')
        if label == 'logit':
            ax.hlines(truth, x + BARS - 0.52, x + BARS + 0.52, color=INK, lw=1.4, zorder=5)
    ax.set_ylim(0, 1.45*(truth.max() if label == 'logit' else
                        max(fits[t][name][label].max() for t, name in at)))
    ax.set_xticks([x + BARS.mean() for x in at.values()])
    ax.set_xticklabels([name for _, name in at] if row else [])
    ax.tick_params(axis='y', labelsize=6.5)
    ax.grid(axis='x', visible=False)
    ax.axvline(5.225, color=MUTED, lw=0.6, ls=(0, (1, 1.4)))
    ax.set_ylabel(f'{title}\n{unit}', fontsize=7, color=colour)
    if row == 0:
        ax.set_title('(b) the coefficients of $x_0$ (dark) and $x_1$ (light)', fontsize=8.5)
    else:
        ax.legend(handles=[plt.Line2D([], [], color=INK, lw=1.4, label='the model\'s weights')],
                  loc='upper right', fontsize=6.4, handlelength=1.2, borderpad=0.1)
        for j, t in enumerate(THRESHOLDS):
            ax.annotate(f'threshold {t}', xy=(2.025 + 6.4*j, 0), xycoords=('data', 'axes fraction'),
                        xytext=(0, -17), textcoords='offset points', fontsize=7, color=INK_2,
                        ha='center', va='top', annotation_clip=False)

ax = fig.add_subplot(spec[:, 2])
ax.axhline(1, color=INK, lw=1.0, ls=(0, (4, 1.6)), label='the model: equal')
for label, (_, colour, title, _) in SURROGATES.items():
    ax.plot(SWEEP, ratio[label], color=colour, marker='o', ms=2.2, label=title)
for t in THRESHOLDS:
    ax.axvline(t, color=MUTED, lw=0.6, ls=(0, (1, 1.4)))
for text, offset, va in (('more to A', 5, 'bottom'), ('more to B', -5, 'top')):
    ax.annotate(text, xy=(0.05, 1), xycoords=('axes fraction', 'data'), xytext=(0, offset),
                textcoords='offset points', fontsize=6.6, color=INK_2, ha='left', va=va)
ax.set_xscale('logit')
ax.set_yscale('log')
ax.set_xlim(SWEEP[0], SWEEP[-1])       # the threshold falls from left to right
ax.set_xticks([0.99, 0.5, 0.01])
ax.set_xticklabels(['0.99', '0.5', '0.01'], fontsize=7)
ax.minorticks_off()
ax.set_xlabel('decision threshold', fontsize=8)
ax.set_ylabel('$x_0$ coefficient at A over at B', fontsize=7.5)
ax.set_title('(c) who does $x_0$ matter more to?', fontsize=8.5)
ax.legend(loc='lower right', fontsize=6.4, handlelength=1.6, borderpad=0.1)

fig.tight_layout(w_pad=0.9, h_pad=1.6)
fig.savefig(paths.fig('fig_threshold_compare.pdf'))
fig.savefig(paths.fig('fig_threshold_compare.png'))

readings = {
    'toy': toy.LINEAR, 'query_index': QUERIES, 'truth': truth.tolist(), 'f_q': f_q,
    'coef': {label: {str(t): {name: fits[t][name][label].tolist() for name in points}
                     for t in THRESHOLDS} for label in SURROGATES},
    'x0_at_A_over_at_B': {label: {str(t): float(fits[t]['A'][label][0]/fits[t]['B'][label][0])
                                  for t in THRESHOLDS} for label in SURROGATES},
    'x0_at_A_over_at_B_range': {label: [float(ratio[label].min()), float(ratio[label].max())]
                                for label in SURROGATES},
    'x1_at_one_over_x0_at_other': {label: {'0.5, B over A': float(fits[0.5]['B'][label][1]/fits[0.5]['A'][label][0]),
                                           '0.01, A over B': float(fits[0.01]['A'][label][1]/fits[0.01]['B'][label][0])}
                                   for label in SURROGATES},
    'standard_equal_at_threshold': equal,
}
json.dump(readings, open(paths.results('threshold_compare_readings.json'), 'w'), indent=1)
for key, value in readings.items():
    print(key, json.dumps(value))
