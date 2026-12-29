'''
Imbalanced models explained from the data sampler with imbalanced or balanced reference data.

usage:  N_JOBS=10 python run_reference_control.py [seeds]   (writes results/reference_control.csv)
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'cikm_extended'))
from common import setup   # noqa: F401, E402
from common import boxes, evaluate, tasks   # noqa: E402

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
from joblib import Parallel, delayed   # noqa: E402
from run_switches import RESULTS, Bins, Variant   # noqa: E402

QUERIES = 6


def balanced(test, seed):
    '''every minority test point and as many majority ones'''
    y = test['y']
    rng = np.random.default_rng([seed, 20261229])
    keep = np.concatenate([np.flatnonzero(y == 1), rng.choice(np.flatnonzero(y == 0), size=int((y == 1).sum()), replace=False)])
    return {'X': test['X'][keep], 'y': y[keep]}


def job(dataset, family, seed):
    warnings.filterwarnings('ignore')
    task = tasks.load(dataset, 'imbalanced', seed)
    box = boxes.build(task, family, arms=('plain',), deltas=())[0]['plain']
    points = [q for where, _, _, q in evaluate.query_points(task, line=0, per_class=QUERIES//2)]
    rows = []
    for name, data in (('200:20', task.test), ('balanced', balanced(task.test, seed))):
        bins = Bins(data['X'])
        for binned in (False, True):
            share = []
            for q in points:
                e = Variant(box, q, data, bins, binned, False, False, samples=5000)
                share.append(float(e.sample_class.mean()))
            share = np.minimum(share, 1 - np.array(share))
            rows.append({'dataset': dataset, 'family': family, 'seed': seed, 'reference': name,
                         'features': 'bins' if binned else 'raw', 'rarer': float(np.mean(share)),
                         'one-sided': float(np.mean(share < 0.01)),
                         'model positive rate, test': float(box.predict(task.test['X']).mean())})
    return rows


if __name__ == '__main__':
    seeds = range(int(sys.argv[1])) if len(sys.argv) > 1 else range(5)
    todo = [(d, f, s) for s in seeds for d in tasks.DATASETS['imbalanced'] for f in boxes.FAMILIES]
    out = Parallel(n_jobs=int(os.environ.get('N_JOBS', 10)))(delayed(job)(*t) for t in todo)
    frame = pd.DataFrame([r for rows in out for r in rows])
    frame.to_csv(os.path.join(RESULTS, 'reference_control.csv'), index=False)
    per = frame.groupby(['reference', 'features', 'dataset'])[['rarer', 'one-sided']].mean().groupby(['reference', 'features']).mean()
    print(len(todo), 'models')
    print(per.round(3).to_string())
    print(frame.groupby(['reference', 'features', 'family'])['one-sided'].mean().unstack('family').round(2).to_string())
    print('models predicting under 1% positive on the test set:', round(float((frame.drop_duplicates(['dataset', 'family', 'seed'])['model positive rate, test'] < 0.01).mean()), 3))
