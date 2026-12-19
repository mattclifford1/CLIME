'''
Fidelity and the sample's class mix along the query line, for each choice of representation and sampling (-> figs/switches.pdf).

usage:  python make_figure.py
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'logit_lime'))

from common.style import *
import numpy as np
import pandas as pd

rows = pd.read_csv(os.path.join(HERE, 'results', 'switches.csv'))
line = rows[rows['where'] == 'line'].copy()
other = line['other class share of sample']
line['rarer class share'] = np.minimum(other, 1 - other)
LINES = {   # variant: (label, colour, dashes)
    'raw, around query (CIKM LIME)': ('raw features, sampled around the query (LIME in CIKM\'23)', BLUE, '-'),
    'raw, around query, class weights (CLIME)': ('the same with class weights (CLIME)', BLUE, '--'),
    'raw, from data': ('raw features, sampled from the data', AQUA, '-'),
    'bins, from data (lime default)': ('bins, sampled from the data (the lime package default)', ORANGE, '-'),
    'bins, from data, class weights': ('the same with class weights', ORANGE, '--'),
}
x = np.linspace(0, 1, 20)

fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(wspace=0.3))
for variant, (label, colour, dashes) in LINES.items():
    mean = line[line['variant'] == variant].groupby('index').mean(numeric_only=True)
    b.plot(x, mean['fidelity, test set, local weights'], dashes, color=colour, label=label)
    if dashes == '-':
        a.plot(x, mean['rarer class share'], dashes, color=colour)
a.set(ylim=(0, 0.5), ylabel="share of the sample in its rarer class,\nas the model labels it")
b.set(ylim=(0.6, 1.0), ylabel='fidelity on the test set, locality weighted')
fig.supxlabel('position of the query on the line between the class means', fontsize=9, y=-0.04)
fig.legend(*b.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=1)
fig.savefig(os.path.join(HERE, 'figs', 'switches.pdf'))
fig.savefig(os.path.join(HERE, 'figs', 'switches.png'))
