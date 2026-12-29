'''
The switches of run_switches.py on the CIKM extension's datasets, model families and seeds.

usage:  N_JOBS=10 python run_switches_extended.py [seeds]   (writes results/switches_extended.parquet)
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

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
from joblib import Parallel, delayed   # noqa: E402
import clime   # noqa: E402
from run_switches import RESULTS, VARIANTS, Bins, Variant, own_bin_share, scores   # noqa: E402

SETTINGS = ('balanced', 'imbalanced')
RAW = os.path.join(RESULTS, 'raw_extended')
SAMPLES = 5000


def job(dataset, setting, family, seed):
    path = os.path.join(RAW, f'{setting}__{dataset}__{family}__{seed}.csv'.replace(' ', '_'))
    if os.path.exists(path):
        return None
    warnings.filterwarnings('ignore')
    try:
        task = tasks.load(dataset, setting, seed)
        box = boxes.build(task, family, arms=('plain',), deltas=())[0]['plain']
        test, bins = task.test, Bins(task.test['X'])
        q0 = evaluate.query_points(task)[0][3]
        for weighted, name in ((False, 'bLIMEy (normal)'), (True, 'bLIMEy (cost sensitive sampled)')):
            mine = Variant(box, q0, test, bins, False, True, weighted).get_explanation()
            theirs = clime.explainer.AVAILABLE_EXPLAINERS[name](box, q0, test).get_explanation()
            assert np.allclose(mine, theirs, atol=1e-8), name
        rows, coefs, codes = [], {v: [] for v in VARIANTS}, []
        for where, index, label, q in evaluate.query_points(task, per_class=20):
            box.clear()
            if where == 'test':
                codes.append(bins.code(q)[0])
            for variant, (binned, around, cw) in VARIANTS.items():
                e = Variant(box, q, test, bins, binned, around, cw, samples=SAMPLES)
                if where == 'test':
                    coefs[variant].append(e.get_explanation())
                rows.append({'dataset': dataset, 'setting': setting, 'family': family, 'seed': seed,
                             'where': where, 'index': index, 'variant': variant,
                             'p_query': float(box.predict_proba(np.atleast_2d(q))[0, 1]),
                             **scores(e, box, test, q)})
        frame = pd.DataFrame(rows)
        share = {v: own_bin_share(np.array(c), np.array(codes)) for v, c in coefs.items()}
        frame['own-bin share'] = frame['variant'].map(share)
        frame.to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
        return None
    except Exception:   # noqa: BLE001
        return f'{setting} | {dataset} | {family} | {seed}\n{traceback.format_exc()}'


if __name__ == '__main__':
    seeds = range(int(sys.argv[1])) if len(sys.argv) > 1 else range(3)
    os.makedirs(RAW, exist_ok=True)
    todo = [(d, s, f, seed) for seed in seeds for s in SETTINGS for d in tasks.DATASETS[s]
            for f in boxes.FAMILIES]
    errors = [e for e in Parallel(n_jobs=int(os.environ.get('N_JOBS', 10)), verbose=5)(
        delayed(job)(*t) for t in todo) if e]
    print(len(todo), 'jobs,', len(errors), 'failed')
    for e in errors:
        print(e)
    files = [os.path.join(RAW, f) for f in sorted(os.listdir(RAW)) if f.endswith('.csv')]
    pd.concat([pd.read_csv(f) for f in files]).to_parquet(os.path.join(RESULTS, 'switches_extended.parquet'), compression='zstd')
