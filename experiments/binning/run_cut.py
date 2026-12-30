'''
The class weights' gain against a moved cut of the unweighted surrogate, for each representation and sampler of run_switches.py.

usage:  N_JOBS=6 python run_cut.py [seeds]   (writes results/cut.parquet)
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import os
import sys
import traceback
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'cikm_extended'))
from common import setup   # noqa: F401, E402
from common import boxes, evaluate, tasks   # noqa: E402
from common import scores as sc   # noqa: E402
from common.surrogates import balanced_threshold, matched_cut   # noqa: E402

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
from joblib import Parallel, delayed   # noqa: E402
from clime.data.utils import costs   # noqa: E402
from run_switches import RESULTS, Bins, Variant   # noqa: E402

SETTINGS = ('balanced', 'imbalanced')
RAW = os.path.join(RESULTS, 'raw_cut')
SAMPLES = 5000
DESIGNS = {   # name: (binned, around_query)
    'raw, around query': (False, True),
    'raw, from data': (False, False),
    'bins, around query': (True, True),
    'bins, from data': (True, False),
}
PLAIN, WEIGHTED, MATCHED, RETHRESHOLDED, LOG_ODDS = (
    'plain', 'class weights', 'matched cut', 're-threshold', 'log-odds')


def surrogates(box, q, test, bins, binned, around):
    '''{arm: (surrogate, cut)} on one sample, and how the weighted and log-odds coefficients sit against the plain ones'''
    plain = Variant(box, q, test, bins, binned, around, False, samples=SAMPLES)
    weighted = Variant(box, q, test, bins, binned, around, True, samples=SAMPLES)
    log_odds = Variant(box, q, test, bins, binned, around, False, samples=SAMPLES, log_odds=True)
    score, k, label = plain.score(plain.sample), plain.kernel, plain.sample_class.astype(np.int64)
    share = (k*(weighted.score(plain.sample) >= 0.5)).sum()/k.sum()
    arms = {PLAIN: (plain, 0.5), WEIGHTED: (weighted, 0.5),
            MATCHED: (plain, matched_cut(score, k, share)),
            RETHRESHOLDED: (plain, balanced_threshold(score, label, k)),
            LOG_ODDS: (log_odds, 0.0)}
    with_weights = sc.explanation_agreement(plain.get_explanation(), weighted.get_explanation())
    with_log_odds = sc.explanation_agreement(plain.get_explanation(), log_odds.get_explanation())
    described = {'sample share class 1': float(label.mean()),
                 'weighted cosine': with_weights['cosine'], 'weighted size': with_weights['norm_ratio'],
                 'weighted same top': with_weights['same_top'], 'log-odds cosine': with_log_odds['cosine']}
    return arms, described


def compact(frame):
    '''single-precision scores and categorical labels, to keep the results file small'''
    floats = frame.select_dtypes('float64').columns
    labels = ['dataset', 'setting', 'family', 'where', 'design', 'arm']
    frame = frame.astype({**{c: 'float32' for c in floats}, **{c: 'category' for c in labels},
                          'weighted same top': 'float32'})
    # the comparisons of coefficients are the same on every arm of a query point
    frame.loc[frame['arm'] != PLAIN, ['weighted cosine', 'weighted size', 'weighted same top', 'log-odds cosine']] = np.nan
    return frame


def job(dataset, setting, family, seed):
    path = os.path.join(RAW, f'{setting}__{dataset}__{family}__{seed}.csv'.replace(' ', '_'))
    if os.path.exists(path):
        return None
    warnings.filterwarnings('ignore')
    try:
        task = tasks.load(dataset, setting, seed)
        box = boxes.build(task, family, arms=('plain',), deltas=())[0]['plain']
        test, bins = task.test, Bins(task.test['X'])
        f_class = box.predict(test['X'])
        rows = []
        for where, index, label, q in evaluate.query_points(task, per_class=20):
            box.clear()
            w = costs.weights_based_on_distance(q, test['X'])
            for design, (binned, around) in DESIGNS.items():
                arms, described = surrogates(box, q, test, bins, binned, around)
                ranked = {}
                for arm, (surrogate, cut) in arms.items():
                    g = surrogate.score(test['X'])
                    if id(surrogate) not in ranked:
                        ranked[id(surrogate)] = sc.ranking(g, f_class, w)
                    rows.append({'dataset': dataset, 'setting': setting, 'family': family, 'seed': seed,
                                 'where': where, 'index': index, 'design': design, 'arm': arm, 'cut': cut,
                                 **sc.operating_point(g, cut, f_class, w), 'auc': ranked[id(surrogate)],
                                 'positive share': float((w*(g >= cut)).sum()/w.sum()), **described})
        frame = pd.DataFrame(rows)
        frame.to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
        return None
    except Exception:   # noqa: BLE001
        return f'{setting} | {dataset} | {family} | {seed}\n{traceback.format_exc()}'


if __name__ == '__main__':
    seeds = range(int(sys.argv[1])) if len(sys.argv) > 1 else range(5)
    os.makedirs(RAW, exist_ok=True)
    todo = [(d, s, f, seed) for seed in seeds for s in SETTINGS for d in tasks.DATASETS[s]
            for f in boxes.FAMILIES]
    errors = [e for e in Parallel(n_jobs=int(os.environ.get('N_JOBS', 6)), verbose=5)(
        delayed(job)(*t) for t in todo) if e]
    print(len(todo), 'jobs,', len(errors), 'failed')
    for e in errors:
        print(e)
    files = [os.path.join(RAW, f) for f in sorted(os.listdir(RAW)) if f.endswith('.csv')]
    compact(pd.concat([pd.read_csv(f) for f in files])).to_parquet(
        os.path.join(RESULTS, 'cut.parquet'), compression='zstd', compression_level=19)
