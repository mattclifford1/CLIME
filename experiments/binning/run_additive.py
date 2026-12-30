'''
The lime default (bins, sampled from the data) against an exact truth, on models whose log-odds is a sum of one term per feature.

The truth is each term's mean in the query's bin minus its mean in the other bins (Garreau and von Luxburg 2020, Proposition 3).

usage:  N_JOBS=4 python run_additive.py [seeds]   (writes results/additive.parquet)
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import os
import sys
import traceback
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'cikm_extended'))
from common import setup   # noqa: F401, E402
from common import evaluate, tasks   # noqa: E402
from common import scores as sc   # noqa: E402

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
from joblib import Parallel, delayed   # noqa: E402
from scipy.special import expit   # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier   # noqa: E402
from sklearn.linear_model import LogisticRegression   # noqa: E402
from sklearn.naive_bayes import GaussianNB   # noqa: E402
from run_switches import RESULTS, Bins, Variant   # noqa: E402

SETTINGS = ('balanced', 'imbalanced')
SAMPLES, TRUTH_SAMPLES = 5000, 20000
FAMILIES = {
    'Logistic': lambda seed: LogisticRegression(max_iter=2000),
    'Boosted stumps': lambda seed: HistGradientBoostingClassifier(max_depth=1, random_state=seed),
    'Gaussian naive Bayes': lambda seed: GaussianNB(),
}
ARMS = {   # name: (class weights, log-odds target)
    'probability': (False, False),
    'probability, class weights': (True, False),
    'log-odds': (False, 'model'),
    'log-odds, from the probability': (False, True),
}


class Additive:
    '''a fitted classifier whose log-odds is a sum of one term per feature'''
    def __init__(self, model):
        self.model = model

    def log_odds(self, X):
        X = np.atleast_2d(X)
        if isinstance(self.model, GaussianNB):
            joint = self.model.predict_joint_log_proba(X)
            return joint[:, 1] - joint[:, 0]
        return self.model.decision_function(X)

    def predict_proba(self, X):
        p = expit(self.log_odds(X))
        return np.stack([1 - p, p], axis=1)

    def predict(self, X):
        return (self.log_odds(X) > 0).astype(np.int64)


class Truth:
    '''mean of each feature's log-odds term in a bin minus its mean in the other bins, under lime's sampler'''
    def __init__(self, box, bins, rng):
        S = bins.sample(TRUTH_SAMPLES, rng)
        codes, ref = bins.code(S), S[0]
        d = S.shape[1]
        self.bins, self.mean, self.freq = bins, np.zeros((d, 4)), np.zeros((d, 4))
        term = np.zeros_like(S)
        for j in range(d):
            alone = np.tile(ref, (len(S), 1))
            alone[:, j] = S[:, j]
            term[:, j] = box.log_odds(alone)
            for b in range(4):
                inside = codes[:, j] == b
                self.freq[j, b] = inside.mean()
                self.mean[j, b] = term[inside, j].mean() if inside.any() else 0.0
        whole, base = box.log_odds(S[:500]), box.log_odds(ref[None])[0]
        self.additivity_error = float(np.abs(term[:500].sum(axis=1) - (d - 1)*base - whole).max()
                                      / max(np.abs(whole).max(), 1e-12))

    def at(self, q):
        own = self.bins.code(q)[0]
        out = np.zeros(len(own))
        for j, b in enumerate(own):
            other = self.freq[j].copy()
            other[b] = 0
            if other.sum() > 0 and self.freq[j, b] > 0:
                out[j] = self.mean[j, b] - (other*self.mean[j]).sum()/other.sum()
        return out


def job(dataset, setting, family, seed):
    warnings.filterwarnings('ignore')
    try:
        task = tasks.load(dataset, setting, seed)
        box = Additive(FAMILIES[family](seed).fit(task.train['X'], task.train['y']))
        test, bins = task.test, Bins(task.test['X'])
        truth = Truth(box, bins, np.random.default_rng([seed, 20261229]))
        assert truth.additivity_error < 1e-6, truth.additivity_error
        minority_share = float(box.predict(test['X']).mean())
        rows = []
        for _, index, label, q in evaluate.query_points(task, line=0, per_class=20):
            target = truth.at(q)
            for arm, (weights, log_odds) in ARMS.items():
                e = Variant(box, q, test, bins, True, False, weights, samples=SAMPLES,
                            log_odds=box.log_odds if log_odds == 'model' else log_odds)
                found = sc.explanation_agreement(target, e.get_explanation())
                rows.append({'dataset': dataset, 'setting': setting, 'family': family, 'seed': seed,
                             'index': index, 'label': label, 'arm': arm,
                             'p_query': float(box.predict_proba(q[None])[0, 1]),
                             'model minority share': minority_share,
                             'sample share class 1': float(e.sample_class.mean()),
                             'truth size': float(np.linalg.norm(target)), **found})
        return pd.DataFrame(rows), None
    except Exception:   # noqa: BLE001
        return None, f'{setting} | {dataset} | {family} | {seed}\n{traceback.format_exc()}'


if __name__ == '__main__':
    seeds = range(int(sys.argv[1])) if len(sys.argv) > 1 else range(5)
    todo = [(d, s, f, seed) for seed in seeds for s in SETTINGS for d in tasks.DATASETS[s]
            for f in FAMILIES]
    import run_additive   # workers unpickle the job by reference to this module
    done = Parallel(n_jobs=int(os.environ.get('N_JOBS', 4)), verbose=5)(
        delayed(run_additive.job)(*t) for t in todo)
    errors = [e for _, e in done if e]
    print(len(todo), 'jobs,', len(errors), 'failed')
    for e in errors:
        print(e)
    pd.concat([f for f, _ in done if f is not None]).to_parquet(
        os.path.join(RESULTS, 'additive.parquet'), compression='zstd', compression_level=19)
