'''
The CIKM'23 experiment with LIME's representation and its sampling switched separately.

Same data, model, query line and scores as ../cikm_extended/run_reproduce.py, one seed.

usage:  python run_switches.py   (writes results/switches.csv and results/own_bin.csv)
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import os
import numpy as np
import pandas as pd
from scipy.stats import truncnorm
from sklearn.linear_model import Ridge
import clime
from clime.data.utils import costs
from clime.models.logit_regression import logits
from clime.evaluation import key_points as kp
from clime.evaluation import faithfulness as fa

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

CONFIGURATIONS = {
    'Gaussian, means at ±1': ('Gaussian', [[-1, -1], [1, 1]], True),
    'Breast Cancer': ('Breast Cancer', None, True),
    'Banknote Authentication': ('Banknote Authentication', None, True),
    'Pima Indian Diabetes': ('Pima Indian Diabetes', None, True),
}


def options(dataset, means, standardise):
    return {'data params': {'class_samples': (200, 200), 'percent of data': 0.11,
                            'moons_noise': 0.2,
                            'gaussian_means': means or [[-1, -1], [1, 1]],
                            'gaussian_covs': [[[1, 0], [0, 1]], [[1, 0], [0, 1]]]},
            'dataset': dataset, 'standardise data': standardise,
            'dataset rebalancing': 'none', 'model': 'Random Forest',
            'model balancer': 'none', 'explainer': 'bLIMEy (normal)',
            'evaluation metric': 'fidelity (local)',
            'evaluation points': 'between_class_means', 'evaluation data': 'test data'}


class Bins:
    '''quartile bins of a data set, with lime's draw of a value inside a bin'''
    def __init__(self, X):
        self.edges = np.percentile(X, [25, 50, 75], axis=0).T          # (d, 3)
        codes = self.code(X)
        d = X.shape[1]
        self.freq = np.zeros((d, 4)); self.mean = np.zeros((d, 4)); self.sd = np.zeros((d, 4))
        self.lo = np.zeros((d, 4)); self.hi = np.zeros((d, 4))
        for j in range(d):
            bounds = np.concatenate([[X[:, j].min()], self.edges[j], [X[:, j].max()]])
            for b in range(4):
                inside = X[codes[:, j] == b, j]
                self.freq[j, b] = len(inside)/len(X)
                self.mean[j, b] = inside.mean() if len(inside) else bounds[b]
                self.sd[j, b] = (inside.std() if len(inside) else 0) + 1e-11
                self.lo[j, b], self.hi[j, b] = bounds[b], bounds[b + 1]

    def code(self, X):
        X = np.atleast_2d(X)
        return np.stack([np.searchsorted(self.edges[j], X[:, j]) for j in range(X.shape[1])], axis=1)

    def sample(self, n, rng):
        d = self.edges.shape[0]
        X = np.zeros((n, d))
        for j in range(d):
            f = self.freq[j]/self.freq[j].sum()
            b = rng.choice(4, size=n, p=f)
            m, s, lo, hi = self.mean[j, b], self.sd[j, b], self.lo[j, b], self.hi[j, b]
            flat, hi = hi <= lo, np.maximum(hi, lo + 1e-9)
            # a bin of one tied value returns it exactly, so the value keeps its bin
            X[:, j] = np.where(flat, lo, truncnorm.rvs((lo - m)/s, (hi - m)/s, loc=m, scale=s, random_state=rng))
            assert (np.searchsorted(self.edges[j], X[:, j]) == b).all(), 'a sampled value left its bin'
        return X


class Variant:
    '''LIME with the representation (raw or bins) and the sampling (around the query or from the data) chosen separately'''
    def __init__(self, clf, q, test_data, bins, binned, around_query, class_weights, samples=10000, log_odds=False):
        '''log_odds: fit the log-odds, from the clipped probability (True) or from a function of X'''
        self.q, self.bins, self.binned = np.asarray(q, float), bins, binned
        Xd = test_data['X']
        if around_query:
            rng = clime.utils.rng_from_point(q, salt='surrogate training sample')
            Xs = rng.multivariate_normal(q, np.cov(Xd.T), samples)
        else:
            rng = clime.utils.rng_from_point(q, salt='binning check, data sample')
            Xs = bins.sample(samples, rng) if binned else rng.normal(Xd.mean(0), Xd.std(0), (samples, Xd.shape[1]))
        p = clf.predict_proba(Xs)
        self.q_code = bins.code(q)[0]
        Z = self.represent(Xs)
        centre = np.ones(Z.shape[1]) if binned else self.q
        w = costs.weights_based_on_distance(centre, Z)
        self.kernel = w.copy()
        self.sample_class = np.round(p[:, 1])
        if class_weights:
            cw = costs.weight_based_on_class_imbalance({'X': Xs, 'y': clf.predict(Xs)})
            w = w*np.dot(np.round(p), cw.T)
        self.sample, self.cut = Xs, 0.0 if log_odds else 0.5
        target = p if not log_odds else log_odds(Xs) if callable(log_odds) else logits(p[:, 1])
        self.surrogate_model = Ridge(alpha=1, fit_intercept=True).fit(Z, target, sample_weight=w)

    def represent(self, X):
        return (self.bins.code(X) == self.q_code).astype(float) if self.binned else np.atleast_2d(X)

    def predict_proba(self, X):
        return np.clip(self.surrogate_model.predict(self.represent(X)), 0, 1)

    def score(self, X):
        '''the surrogate's unclipped estimate of P(class 1), or of its log-odds'''
        s = self.surrogate_model.predict(self.represent(X))
        return s if s.ndim == 1 else s[:, 1]

    def predict(self, X):
        return (self.score(X) >= self.cut).astype(np.int64)

    def get_explanation(self):
        return np.atleast_2d(self.surrogate_model.coef_)[-1, :]


VARIANTS = {   # name: (binned, around_query, class_weights)
    'raw, around query (CIKM LIME)': (False, True, False),
    'raw, around query, class weights (CLIME)': (False, True, True),
    'raw, from data': (False, False, False),
    'raw, from data, class weights': (False, False, True),
    'bins, around query': (True, True, False),
    'bins, around query, class weights': (True, True, True),
    'bins, from data (lime default)': (True, False, False),
    'bins, from data, class weights': (True, False, True),
}


def check_against_bLIMEy(clf, q, test_data, bins):
    a = Variant(clf, q, test_data, bins, False, True, False).get_explanation()
    b = clime.explainer.bLIMEy(clf, q, test_data).get_explanation()
    assert np.allclose(a, b), (a, b)


def check_against_lime_package(clf, points, test_data, bins):
    from lime.lime_tabular import LimeTabularExplainer
    d = test_data['X'].shape[1]
    ex = LimeTabularExplainer(test_data['X'], mode='classification', discretize_continuous=True, random_state=0)
    out = []
    for q in points:
        e = ex.explain_instance(np.asarray(q), clf.predict_proba, num_features=d, num_samples=10000, labels=(1,))
        c = np.zeros(d)
        for i, v in e.local_exp[1]:
            c[i] = v
        mine = Variant(clf, q, test_data, bins, True, False, False).get_explanation()
        out.append(np.corrcoef(c, mine)[0, 1] if np.ptp(c) > 0 and np.ptp(mine) > 0 else np.nan)
    return out


def within_class(expl, clf, test_data, q):
    '''locality-weighted fidelity among the test points the model puts in each class, and their mean'''
    X = test_data['X']
    f, agree, w = clf.predict(X), clf.predict(X) == expl.predict(X), costs.weights_based_on_distance(q, X)
    rate = [float((agree*w)[f == c].sum()/w[f == c].sum()) if (f == c).any() else np.nan for c in (0, 1)]
    return {'fidelity, model class 0': rate[0], 'fidelity, model class 1': rate[1],
            'balanced fidelity, model classes': (rate[0] + rate[1])/2}


def scores(expl, clf, test_data, q):
    local = kp.get_local_points(test_data, q, samples=1000)
    same = (clf.predict(np.atleast_2d(q))[0] == expl.sample_class)
    k = expl.kernel
    return {
        **within_class(expl, clf, test_data, q),
        'fidelity, test set, local weights': fa.local_fidelity(expl, clf, test_data, q),
        'fidelity, test set': fa.fidelity(expl, clf, test_data),
        'balanced fidelity, test set': fa.bal_fidelity(expl, clf, test_data),
        'fidelity, sample around query': fa.fidelity(expl, clf, local),
        'other class share of sample': float(1 - same.mean()),
        'other class share, kernel weighted': float(1 - (same*k).sum()/k.sum()),
        'effective sample share': float(k.sum()**2/(k**2).sum()/len(k)),
    }


def own_bin_share(coefs, codes):
    '''share of each coefficient's variance across query points that lies between its own feature's bins'''
    out = []
    for j in range(coefs.shape[1]):
        c, b = coefs[:, j], codes[:, j]
        total = ((c - c.mean())**2).sum()
        if total > 1e-18:
            out.append(sum((b == k).sum()*(c[b == k].mean() - c.mean())**2 for k in np.unique(b))/total)
    return float(np.mean(out))


if __name__ == '__main__':
    rows, own = [], []
    for name, (dataset, means, standardise) in CONFIGURATIONS.items():
        train, test, clf = clime.pipeline.construct(options(dataset, means, standardise)).get_data_and_model()
        bins = Bins(test['X'])
        line, _ = kp.get_points_between_class_means(test)
        rng = np.random.default_rng(0)
        pts = test['X'][rng.choice(len(test['X']), size=min(100, len(test['X'])), replace=False)]
        check_against_bLIMEy(clf, line[3], test, bins)
        agreement = check_against_lime_package(clf, list(pts[:5]), test, bins)
        print(name, 'agreement with the lime package', np.round(agreement, 3), flush=True)
        for where, points in (('line', line), ('test points', list(pts[:40]))):
            for i, q in enumerate(points):
                for variant, (binned, around, cw) in VARIANTS.items():
                    e = Variant(clf, q, test, bins, binned, around, cw)
                    rows.append({'configuration': name, 'where': where, 'index': i, 'variant': variant,
                                 'p_query': float(clf.predict_proba(np.atleast_2d(q))[0, 1]),
                                 **scores(e, clf, test, q)})
        codes = bins.code(pts)
        for variant in ('raw, around query (CIKM LIME)', 'bins, around query', 'bins, from data (lime default)'):
            binned, around, cw = VARIANTS[variant]
            coefs = np.array([Variant(clf, q, test, bins, binned, around, cw, samples=5000).get_explanation()
                              for q in pts])
            own.append({'configuration': name, 'variant': variant, 'points': len(pts),
                        'lime package agreement': float(np.nanmean(agreement)),
                        'own-bin share': own_bin_share(coefs, codes)})
    frame, own = pd.DataFrame(rows), pd.DataFrame(own)
    frame.to_csv(os.path.join(RESULTS, 'switches.csv'), index=False)
    own.to_csv(os.path.join(RESULTS, 'own_bin.csv'), index=False)
    pd.set_option('display.width', 250)
    print(frame.groupby(['where', 'variant'], sort=False).mean(numeric_only=True).drop(columns='index').round(3).to_string())
    print(own.pivot(index='configuration', columns='variant', values='own-bin share').round(2).to_string())
