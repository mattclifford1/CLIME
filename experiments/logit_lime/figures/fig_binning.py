'''
LIME on logistic regressions: what binning costs, and what the probability target costs (-> figs/fig_binning.pdf).

usage:  python figures/fig_binning.py
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import paths
from common.style import *
from matplotlib.lines import Line2D

import json
import numpy as np
import pandas as pd

results = json.load(open(paths.results('results_binning.json')))
rows = pd.concat([pd.DataFrame(r['rows']).assign(has_categories=r['categorical'] > 0)
                  for r in results.values()])
key = ['has_categories', 'dataset', 'binned', 'space']
rank = rows[rows['shift'] == '0'].groupby(key)['rank'].mean()
size = rows.pivot_table(index=key + ['point'], columns='shift', values='size')
size = pd.DataFrame({s: size[s]/size['0'] for s in ('0', '10', '100')}).groupby(key).median()

COLOUR = {'probability': BLUE, 'log-odds': ORANGE}
NAME = {'probability': 'fitted to the probability', 'log-odds': 'fitted to the log-odds'}
order = sorted(results, key=lambda d: (results[d]['categorical'] > 0, d))
n_numeric = sum(not r['categorical'] for r in results.values())
y = {d: -i - (i >= n_numeric)*0.8 for i, d in enumerate(order)}

fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.28))
for (_, d, binned, space), v in rank.items():
    a.plot(v, y[d] + (0.14 if space == 'probability' else -0.14), 'o', ms=5, mec=COLOUR[space], mew=1.2,
           mfc='white' if binned else COLOUR[space], clip_on=False, zorder=3)
a.set_yticks(list(y.values()), list(y))
a.text(0.0, 0.55, 'numeric features only', color=INK_2, fontsize=8, style='italic')
a.text(0.0, -n_numeric - 0.25, 'with categorical features', color=INK_2, fontsize=8, style='italic')
a.set(xlim=(0, 1.02), ylim=(min(y.values()) - 0.6, 1.1), xlabel="rank correlation with the model's own terms",
      title='(a) Binning costs the ranking')
a.grid(axis='y', visible=False)

for binned in (False, True):
    for space in COLOUR:
        each = size.xs((binned, space), level=('binned', 'space'))
        b.plot([1, 10, 100], each[['0', '10', '100']].mean(), '--' if binned else '-', color=COLOUR[space],
               marker='o', ms=5, mec=COLOUR[space], mfc='white' if binned else COLOUR[space], mew=1.2,
               zorder=4 if binned else 3)
b.set_xscale('log')
b.set_xticks([1, 10, 100], ['as trained', '10:1', '100:1'])
b.minorticks_off()
b.set(ylim=(0, 1.08), xlabel='class ratio the log-odds are shifted by', ylabel='size of the explanation, relative',
      title='(b) The probability costs the size')
handles = [Line2D([], [], color=COLOUR[s], marker='o', ls='', ms=5, label=NAME[s]) for s in COLOUR]
handles += [Line2D([], [], color=INK_2, marker='o', ls='-', ms=5, label='raw features'),
            Line2D([], [], color=INK_2, marker='o', ls='--', mfc='white', ms=5, label='binned (the default)')]
fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.1))
for ext in ('pdf', 'png'):
    fig.savefig(paths.fig(f'fig_binning.{ext}'))

group = rank.groupby(['has_categories', 'binned', 'space'])
readings = {
    'datasets': {d: {k: r[k] for k in ('n', 'd', 'categorical', 'accuracy', 'positive_share')}
                 for d, r in results.items()},
    'rank_mean': {'/'.join(map(str, k)): round(float(v), 3) for k, v in group.mean().items()},
    'rank_range': {'/'.join(map(str, k)): [round(float(g.min()), 3), round(float(g.max()), 3)] for k, g in group},
    'rank_per_dataset': {'/'.join(map(str, k[1:])): round(float(v), 3) for k, v in rank.items()},
    'rank_numeric_features': {'/'.join(map(str, k)): round(float(v), 3) for k, v in
                              rows[rows['shift'] == '0'].groupby(key)['rank_numeric'].mean()
                              .groupby(['has_categories', 'binned', 'space']).mean().items()},
    'rank_by_shift': {'/'.join(map(str, k)): round(float(v), 3) for k, v in
                      rows.groupby(key + ['shift'])['rank'].mean()
                      .groupby(['has_categories', 'binned', 'space', 'shift']).mean().items()},
    'size_mean': {'/'.join(map(str, k)): v.round(3).to_dict() for k, v in
                  size.groupby(['binned', 'space']).mean().iterrows()},
    'size_range': {f'{b_}/{s_}/{c}': [round(float(g[c].min()), 3), round(float(g[c].max()), 3)]
                   for (b_, s_), g in size.groupby(['binned', 'space']) for c in ('10', '100')},
}
json.dump(readings, open(paths.results('binning_readings.json'), 'w'), indent=1)
print(json.dumps(readings, indent=1))
