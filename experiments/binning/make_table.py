'''
Scores of each choice of representation and sampling, averaged over the four configurations (-> figs/switches_table.tex).

usage:  python make_table.py
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
rows = pd.read_csv(os.path.join(HERE, 'results', 'switches.csv'))
other = rows['other class share of sample']
rows['rarer'] = np.minimum(other, 1 - other)
line, points = rows[rows['where'] == 'line'], rows[rows['where'] == 'test points']
score = 'fidelity, test set, local weights'
ENDS, MIDDLE = [0, 1, 2, 17, 18, 19], [8, 9, 10, 11]
NAMES = {
    'raw, around query (CIKM LIME)': r'raw & around the query & no',
    'raw, around query, class weights (CLIME)': r'raw & around the query & yes',
    'raw, from data': r'raw & from the data & no',
    'raw, from data, class weights': r'raw & from the data & yes',
    'bins, around query': r'bins & around the query & no',
    'bins, around query, class weights': r'bins & around the query & yes',
    'bins, from data (lime default)': r'bins & from the data & no',
    'bins, from data, class weights': r'bins & from the data & yes',
}

out = []
for variant, name in NAMES.items():
    l, p = line[line['variant'] == variant], points[points['variant'] == variant]
    cells = [l[l['index'].isin(ENDS)][score].mean(), l[l['index'].isin(MIDDLE)][score].mean(),
             p[score].mean(), p['fidelity, sample around query'].mean(), l['rarer'].min(), l['rarer'].mean()]
    out.append(name + ' & ' + ' & '.join(f'{c:.2f}' for c in cells) + r' \\')
open(os.path.join(HERE, 'figs', 'switches_table.tex'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
own = pd.read_csv(os.path.join(HERE, 'results', 'own_bin.csv'))
print(own.pivot(index='configuration', columns='variant', values='own-bin share').round(2).to_string())
