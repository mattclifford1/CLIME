'''
The switches on the extension's datasets: the sample's class mix, fidelity along the query line, and one-sided samples (-> figs/extended.pdf).

usage:  python make_figure_extended.py
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'logit_lime'))

from common.style import *
import numpy as np
import pandas as pd

rows = pd.read_parquet(os.path.join(HERE, 'results', 'switches_extended.parquet'))
other = rows['other class share of sample']
rows['rarer'] = np.minimum(other, 1 - other)
rows['one-sided'] = rows['rarer'] < 0.01
LINES = {   # variant: (label, colour, dashes)
    'raw, around query (CIKM LIME)': ('raw features, sampled around the query (LIME in CIKM\'23)', BLUE, '-'),
    'raw, around query, class weights (CLIME)': ('the same with class weights (CLIME)', BLUE, '--'),
    'raw, from data': ('raw features, sampled from the data', AQUA, '-'),
    'bins, from data (lime default)': ('bins, sampled from the data (the lime package default)', ORANGE, '-'),
    'bins, from data, class weights': ('the same with class weights', ORANGE, '--'),
}
x = np.linspace(0, 1, 20)


def along(setting, column):
    '''mean over datasets of each dataset's mean, at each line position'''
    line = rows[(rows['where'] == 'line') & (rows['setting'] == setting)]
    return line.groupby(['variant', 'dataset', 'index'])[column].mean().groupby(['variant', 'index']).mean()


fig, (a, b, c) = plt.subplots(1, 3, figsize=(10.2, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 0.8], wspace=0.38))
rarer, fidelity = along('balanced', 'rarer'), along('balanced', 'fidelity, test set, local weights')
for variant, (label, colour, dashes) in LINES.items():
    b.plot(x, fidelity[variant], dashes, color=colour, label=label)
    if dashes == '-':
        a.plot(x, rarer[variant], dashes, color=colour)
a.set(ylim=(0, 0.5), title='(a) 110:110', xlabel='position on the line between the class means',
      ylabel="share of the sample in its rarer class,\nas the model labels it")
b.set(ylim=(0.55, 0.9), title='(b) 110:110', xlabel='position on the line between the class means',
      ylabel='fidelity on the test set, locality weighted')

one = rows.groupby(['setting', 'variant', 'dataset'])['one-sided'].mean().groupby(['setting', 'variant']).mean()
bars = [v for v, (_, _, dashes) in LINES.items() if dashes == '-']
for i, setting in enumerate(('balanced', 'imbalanced')):
    for k, variant in enumerate(bars):
        c.bar(i + (k - 1)*0.26, one[setting][variant], width=0.24, color=LINES[variant][1])
        c.text(i + (k - 1)*0.26, one[setting][variant] + 0.012, f'{100*one[setting][variant]:.0f}%', ha='center', fontsize=7)
c.set_xticks([0, 1], ['110:110', '200:20'])
c.set(ylim=(0, 0.6), title='(c) one-sided samples', ylabel='share of query points whose sample\nis under 1% one class')
c.grid(axis='x', visible=False)
fig.legend(*b.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 1.27), ncol=2)
fig.savefig(os.path.join(HERE, 'figs', 'extended.pdf'))
fig.savefig(os.path.join(HERE, 'figs', 'extended.png'))
