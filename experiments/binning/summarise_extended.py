'''
Summary of run_switches_extended.py by class ratio and variant (-> figs/extended_table_*.tex, results/extended_summary.csv).

usage:  python summarise_extended.py
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
rows = pd.read_parquet(os.path.join(HERE, 'results', 'switches_extended.parquet'))
other = rows['other class share of sample']
rows['rarer'] = np.minimum(other, 1 - other)
rows['one-sided'] = rows['rarer'] < 0.01
SCORE = 'fidelity, test set, local weights'
ENDS, MIDDLE = [0, 1, 2, 17, 18, 19], [8, 9, 10, 11]
rows['part'] = np.where(rows['where'] != 'line', 'test points',
                        np.where(rows['index'].isin(ENDS), 'ends',
                                 np.where(rows['index'].isin(MIDDLE), 'middle', 'between')))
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
unit = ['setting', 'dataset', 'family', 'seed', 'variant']


def per_dataset(frame, column):
    '''mean over query points, seeds and families within a dataset, one value per dataset'''
    return frame.groupby(['setting', 'variant', 'dataset'])[column].mean()


def cell(frame, column):
    d = per_dataset(frame, column)
    return d.groupby(['setting', 'variant']).mean()


table = pd.DataFrame({
    'ends': cell(rows[rows['part'] == 'ends'], SCORE),
    'middle': cell(rows[rows['part'] == 'middle'], SCORE),
    'test points': cell(rows[rows['part'] == 'test points'], SCORE),
    'balanced, test points': cell(rows[rows['part'] == 'test points'], 'balanced fidelity, test set'),
    'around query': cell(rows[rows['part'] == 'test points'], 'fidelity, sample around query'),
    'one-sided, line': cell(rows[rows['where'] == 'line'], 'one-sided'),
    'one-sided, test points': cell(rows[rows['part'] == 'test points'], 'one-sided'),
    'rarer share': cell(rows, 'rarer'),
    'own-bin share': cell(rows[rows['part'] == 'test points'], 'own-bin share'),
})
table.to_csv(os.path.join(HERE, 'results', 'extended_summary.csv'))
pd.set_option('display.width', 250)
for setting in ('balanced', 'imbalanced'):
    t = table.loc[setting].loc[list(NAMES)]
    print(setting, rows[rows['setting'] == setting][['dataset']].nunique().item(), 'datasets,',
          rows[rows['setting'] == setting].groupby(unit[:4]).ngroups, 'fits')
    print(t.round(3).to_string())
    body = [NAMES[v] + ' & ' + ' & '.join(f'{t.loc[v, c]:.2f}' for c in
            ('ends', 'middle', 'test points', 'around query', 'one-sided, line', 'own-bin share')) + r' \\'
            for v in NAMES]
    open(os.path.join(HERE, 'figs', f'extended_table_{setting}.tex'), 'w').write('\n'.join(body) + '\n')

# how many datasets each comparison holds on, and by family
pairs = [('ends', 'raw, around query, class weights (CLIME)', 'raw, around query (CIKM LIME)'),
         ('ends', 'raw, from data', 'raw, around query (CIKM LIME)'),
         ('ends', 'raw, from data', 'raw, around query, class weights (CLIME)'),
         ('ends', 'bins, from data, class weights', 'bins, from data (lime default)'),
         ('test points', 'bins, from data, class weights', 'bins, from data (lime default)'),
         ('test points', 'raw, from data', 'bins, from data (lime default)'),
         ('test points', 'raw, around query (CIKM LIME)', 'bins, from data (lime default)'),
         ('ends', 'bins, from data (lime default)', 'bins, from data (lime default)'),
         ]
for part, a, b in pairs[:-1]:
    d = per_dataset(rows[rows['part'] == part], SCORE)
    f = rows[rows['part'] == part].groupby(['setting', 'variant', 'family'])[SCORE].mean()
    for setting in ('balanced', 'imbalanced'):
        diff = d[setting][a] - d[setting][b]
        fam = (f[setting][a] - f[setting][b])
        print(f'{setting:10s} {part:11s} [{a}] minus [{b}]: {diff.mean():+.3f} +- {1.96*diff.std()/np.sqrt(len(diff)):.3f}, '
              f'higher on {(diff > 0.005).sum()}, lower on {(diff < -0.005).sum()} of {len(diff)}; by family {fam.min():+.3f} to {fam.max():+.3f}')
for setting in ('balanced', 'imbalanced'):
    line = rows[(rows['where'] == 'line') & (rows['setting'] == setting)]
    d = line.groupby(['variant', 'dataset', 'part'])[SCORE].mean().unstack('part')
    gap = d['ends'] - d['middle']
    for v in ('raw, around query (CIKM LIME)', 'bins, from data (lime default)', 'raw, from data'):
        g = gap[v]
        print(f'{setting:10s} ends minus middle [{v}]: {g.mean():+.3f}, ends higher on {(g > 0.005).sum()}, lower on {(g < -0.005).sum()} of {len(g)}')
f = rows[rows['part'] == 'test points'].groupby(['setting', 'variant', 'family'])['own-bin share'].mean().unstack('family')
print(f.loc[(slice(None), ['raw, around query (CIKM LIME)', 'bins, around query', 'bins, from data (lime default)']), :].round(2).to_string())

# fidelity within each of the model's classes, where the model puts test points in both
both = rows.dropna(subset=['balanced fidelity, model classes'])
print('query points whose test set has both model classes:',
      (rows.groupby('setting')['balanced fidelity, model classes'].apply(lambda s: s.notna().mean())).round(3).to_dict())
for column in ('balanced fidelity, model classes', 'fidelity, model class 0', 'fidelity, model class 1'):
    t = both.groupby(['setting', 'variant', 'dataset'])[column].mean().groupby(['setting', 'variant']).mean().unstack(0)
    print(column)
    print(t.loc[list(NAMES)].round(3).to_string())
d = both.groupby(['setting', 'variant', 'dataset'])['balanced fidelity, model classes'].mean()
for a, b in (('raw, around query, class weights (CLIME)', 'raw, around query (CIKM LIME)'),
             ('bins, from data, class weights', 'bins, from data (lime default)'),
             ('raw, from data, class weights', 'raw, from data')):
    for setting in ('balanced', 'imbalanced'):
        diff = d[setting][a] - d[setting][b]
        print(f'{setting:10s} balanced fidelity [{a}] minus [{b}]: {diff.mean():+.3f} +- {1.96*diff.std()/np.sqrt(len(diff)):.3f}, '
              f'higher on {(diff > 0.005).sum()}, lower on {(diff < -0.005).sum()} of {len(diff)}')
# the same, split by whether the default's sample is one-sided
two = both[both['setting'] == 'imbalanced']
for label, mask in (('sample one-sided', two['one-sided']), ('sample holds both classes', ~two['one-sided'])):
    t = two[mask].groupby(['variant', 'dataset'])['balanced fidelity, model classes'].mean().groupby('variant').mean()
    print(label, {v: round(float(t[v]), 3) for v in NAMES if v in t.index})

# agreement on the model's minority points by family, and how one-sidedness splits over models
plain = ['raw, around query (CIKM LIME)', 'raw, from data', 'bins, from data (lime default)', 'bins, from data, class weights']
f = two.groupby(['variant', 'family', 'dataset'])['fidelity, model class 1'].mean().groupby(['variant', 'family']).mean().unstack('family')
print(f.loc[plain].round(2).to_string())
models = rows[rows['setting'] == 'imbalanced'].groupby(['variant', 'dataset', 'family', 'seed'])['one-sided'].mean()
for v in plain[:3]:
    print(f'{v}: one-sided at every query for {100*(models[v] == 1).mean():.0f}% of models, at none for {100*(models[v] == 0).mean():.0f}%')
single = rows[rows['setting'] == 'imbalanced'].groupby('variant')['rarer'].apply(lambda r: (r == 0).mean())
print('sample exactly one class:', {v: round(float(single[v]), 3) for v in plain[:3]})
