'''
The class weights' gain against a moved cut, and each surrogate's distance from the exact truth (-> figs/cut.pdf).

usage:  python make_figure_cut.py
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'logit_lime'))

from common.style import *
import pandas as pd

RESULTS = os.path.join(HERE, 'results')
DESIGNS = {'raw, around query': 'raw,\naround query\n(our LIME)', 'raw, from data': 'raw,\nfrom data',
           'bins, around query': 'bins,\naround query', 'bins, from data': 'bins,\nfrom data\n(lime default)'}
CUTS = {'class weights': ('class weights (CLIME)', BLUE), 'matched cut': ('no weights, cut moved to match', ORANGE)}
ARMS = {'probability': ('probability', ORANGE), 'probability, class weights': ('probability,\nclass weights', BLUE),
        'log-odds': ('log-odds', AQUA)}

cut = pd.read_parquet(os.path.join(RESULTS, 'cut.parquet'))
cut = cut[cut['setting'] == 'imbalanced']
balanced = cut.groupby(['design', 'arm', 'dataset'])['balanced'].mean().unstack('arm')
gain = balanced.sub(balanced['plain'], axis=0).groupby('design').mean()

truth = pd.read_parquet(os.path.join(RESULTS, 'additive.parquet'))
cosine = truth.groupby(['setting', 'arm', 'dataset'])['cosine'].mean().groupby(['setting', 'arm']).mean()

fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.1), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.3))
for k, (arm, (label, colour)) in enumerate(CUTS.items()):
    for i, design in enumerate(DESIGNS):
        a.bar(i + (k - 0.5)*0.36, gain.loc[design, arm], width=0.34, color=colour, label=label if i == 0 else None)
        a.text(i + (k - 0.5)*0.36, gain.loc[design, arm] + 0.003, f'{gain.loc[design, arm]:+.2f}', ha='center', fontsize=7)
a.set_xticks(range(len(DESIGNS)), DESIGNS.values())
a.set(ylim=(0, 0.27), title='(a) 200:20, every model family', ylabel="gain in fidelity averaged over\nthe model's two classes")
a.grid(axis='x', visible=False)
a.legend(loc='upper right')

for k, setting in enumerate(('balanced', 'imbalanced')):
    for i, (arm, (label, colour)) in enumerate(ARMS.items()):
        value = cosine[setting][arm]
        b.bar(i + (k - 0.5)*0.36, value, width=0.34, color=colour, alpha=1 if k else 0.45)
        b.text(i + (k - 0.5)*0.36, value + 0.004, f'{value:.2f}', ha='center', fontsize=7)
b.set_xticks(range(len(ARMS)), [label for label, _ in ARMS.values()])
b.set(ylim=(0.6, 1.1), title='(b) lime default, models with additive log-odds',
      ylabel='cosine with the exact truth')
b.grid(axis='x', visible=False)
b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=0.45), plt.Rectangle((0, 0), 1, 1, color=MUTED)],
         labels=['110:110', '200:20'], loc='upper left', ncol=2)
fig.savefig(os.path.join(HERE, 'figs', 'cut.pdf'))
fig.savefig(os.path.join(HERE, 'figs', 'cut.png'))
