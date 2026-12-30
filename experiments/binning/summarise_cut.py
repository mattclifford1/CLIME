'''
Summary of run_cut.py and run_additive.py (-> results/cut_summary.csv, results/additive_summary.csv, figs/cut_table.tex, figs/additive_table.tex).

usage:  python summarise_cut.py
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS, FIGS = os.path.join(HERE, 'results'), os.path.join(HERE, 'figs')
DESIGNS = ['raw, around query', 'raw, from data', 'bins, around query', 'bins, from data']
ARMS = ['plain', 'class weights', 'matched cut', 're-threshold', 'log-odds']
SCORES = ['fidelity', 'fidelity_0', 'fidelity_1', 'balanced', 'auc']
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)


def over_datasets(frame, by, column):
    '''mean and 1.96 standard errors over datasets of the dataset means'''
    d = frame.groupby([*by, 'dataset'], sort=False)[column].mean()
    g = d.groupby(by, sort=False)
    return g.mean(), 1.96*g.std(ddof=1)/np.sqrt(g.size())


def paired(wide, a, b):
    '''a minus b per dataset: mean, 1.96 standard errors, datasets higher and lower by 0.005'''
    x = (wide[a] - wide[b]).dropna()
    return (x.mean(), 1.96*x.std(ddof=1)/np.sqrt(len(x)), int((x > 0.005).sum()), int((x < -0.005).sum()), len(x))


def cut():
    rows = pd.read_parquet(os.path.join(RESULTS, 'cut.parquet'))
    rows['weighted same top'] = rows['weighted same top'].astype(float)
    table = pd.concat({c: over_datasets(rows, ['setting', 'design', 'arm'], c)[0] for c in SCORES}, axis=1)
    table.to_csv(os.path.join(RESULTS, 'cut_summary.csv'))
    out = []
    for setting in ('balanced', 'imbalanced'):
        part = rows[rows['setting'] == setting]
        print('\n', setting, part['dataset'].nunique(), 'datasets')
        print(table.loc[setting].unstack('arm')[[(c, a) for c in ('fidelity', 'fidelity_1', 'balanced') for a in ARMS]]
              .loc[DESIGNS].round(3).to_string())
        for design in DESIGNS:
            d = part[part['design'] == design]
            line = {'setting': setting, 'design': design}
            for score in ('fidelity', 'balanced'):
                wide = d.groupby(['dataset', 'arm'])[score].mean().unstack('arm')
                gain, matched, reth = (paired(wide, a, 'plain') for a in ('class weights', 'matched cut', 're-threshold'))
                rest = paired(wide, 'class weights', 'matched cut')
                line.update({f'{score}, plain': wide['plain'].mean(),
                             f'{score}, gain of weights': gain[0], f'{score}, gain ±': gain[1],
                             f'{score}, gain of matched cut': matched[0], f'{score}, matched ±': matched[1],
                             f'{score}, weights beyond the cut': rest[0], f'{score}, beyond ±': rest[1],
                             f'{score}, beyond higher': rest[2], f'{score}, beyond lower': rest[3],
                             f'{score}, gain of re-threshold': reth[0], f'{score}, datasets': gain[4]})
            one = d[d['arm'] == 'plain']
            auc = d.groupby(['dataset', 'arm'])['auc'].mean().unstack('arm')
            line.update({'auc, plain': auc['plain'].mean(), 'auc, weights minus plain': paired(auc, 'class weights', 'plain')[0],
                         'auc, log-odds minus plain': paired(auc, 'log-odds', 'plain')[0],
                         'coefficients, cosine': over_datasets(one, ['design'], 'weighted cosine')[0].item(),
                         'coefficients, size': one.groupby('dataset')['weighted size'].median().mean(),
                         'coefficients, same top': over_datasets(one, ['design'], 'weighted same top')[0].item(),
                         'log-odds, cosine with plain': over_datasets(one, ['design'], 'log-odds cosine')[0].item()})
            lo = d.groupby(['dataset', 'arm'])['balanced'].mean().unstack('arm')
            x = paired(lo, 'log-odds', 'plain')
            line.update({'balanced, gain of log-odds': x[0], 'balanced, log-odds ±': x[1],
                         'balanced, log-odds higher': x[2], 'balanced, log-odds lower': x[3]})
            out.append(line)
    out = pd.DataFrame(out).set_index(['setting', 'design'])
    out.to_csv(os.path.join(RESULTS, 'cut_split.csv'))
    print(out.T.round(3).to_string())
    with open(os.path.join(FIGS, 'cut_table.tex'), 'w') as f:
        for setting, score in (('balanced', 'fidelity'), ('imbalanced', 'balanced')):
            f.write(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{'110:110, published fidelity' if setting == 'balanced' else '200:20, fidelity averaged over the two classes of the model'}}}}} \\\\\n")
            for design in DESIGNS:
                r = out.loc[(setting, design)]
                rep, sampler = design.split(', ')
                sampler = 'around the query' if sampler == 'around query' else 'from the data'
                f.write(f"{rep} & {sampler} & {r[f'{score}, plain']:.3f} & ${r[f'{score}, gain of weights']:+.3f}$ & "
                        f"${r[f'{score}, gain of matched cut']:+.3f}$ & "
                        f"${r[f'{score}, weights beyond the cut']:+.3f} \\pm {r[f'{score}, beyond ±']:.3f}$ & "
                        f"${r[f'{score}, gain of re-threshold']:+.3f}$ & "
                        f"{r['coefficients, cosine']:.2f} & {r['coefficients, size']:.1f} \\\\\n")
            if setting == 'balanced':
                f.write('\\midrule\n')


def additive():
    rows = pd.read_parquet(os.path.join(RESULTS, 'additive.parquet'))
    rows['same_top'] = rows['same_top'].astype(float)
    arms = list(dict.fromkeys(rows['arm']))
    cols = ['cosine', 'rank', 'same_top']
    table = pd.concat({c: over_datasets(rows, ['setting', 'family', 'arm'], c)[0] for c in cols}, axis=1)
    table['size'] = rows.groupby(['setting', 'family', 'arm', 'dataset'], sort=False)['norm_ratio'].median().groupby(
        ['setting', 'family', 'arm'], sort=False).mean()
    overall = pd.concat({c: over_datasets(rows, ['setting', 'arm'], c)[0] for c in cols}, axis=1)
    overall['size'] = rows.groupby(['setting', 'arm', 'dataset'], sort=False)['norm_ratio'].median().groupby(
        ['setting', 'arm'], sort=False).mean()
    table.to_csv(os.path.join(RESULTS, 'additive_summary.csv'))
    print(table.round(3).to_string())
    print(overall.round(3).to_string())
    wide = rows.groupby(['setting', 'dataset', 'arm'])['cosine'].mean().unstack('arm')
    for a, b in (('log-odds', 'probability'), ('probability, class weights', 'probability'),
                 ('log-odds, from the probability', 'log-odds')):
        for setting in ('balanced', 'imbalanced'):
            m, ci, up, down, n = paired(wide.loc[setting], a, b)
            print(f'{setting}: {a} minus {b}: {m:+.3f} ± {ci:.3f}, higher on {up}, lower on {down} of {n}')
    print(rows.groupby(['setting', 'family'])['model minority share'].mean().round(3).to_string())
    with open(os.path.join(FIGS, 'additive_table.tex'), 'w') as f:
        for setting in ('balanced', 'imbalanced'):
            for arm in arms:
                r = overall.loc[(setting, arm)]
                by_family = ' & '.join(f"{table.loc[(setting, fam, arm), 'cosine']:.2f}"
                                       for fam in dict.fromkeys(rows['family']))
                f.write(f"{'110:110' if setting == 'balanced' else '200:20'} & {arm} & {by_family} & "
                        f"{r['cosine']:.2f} & {r['rank']:.2f} & {100*r['same_top']:.0f}\\% \\\\\n")


if __name__ == '__main__':
    cut()
    additive()
