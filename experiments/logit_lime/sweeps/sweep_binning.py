'''
LIME's binning against its probability target, on logistic regressions whose log-odds terms are known.

Runs the official lime package with numeric features binned (its default) or raw, fitted to the
probability or the log-odds, with the model's log-odds moved by a constant as a change of class ratio would.

usage:  python sweeps/sweep_binning.py [results_binning.json]
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import paths

import json
import warnings
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml, load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings('ignore')

N_SAMPLES, N_POINTS, MAX_ROWS = 5000, 50, 6000
SHIFTS = {'0': 0.0, '10': -np.log(10), '100': -np.log(100)}
TITANIC = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']
OPENML = {   # name: (openml arguments, positive class, columns kept)
    'Banknote': (dict(name='banknote-authentication', version=1), '2', None),
    'Haberman': (dict(name='haberman', version=1), '2', None),
    'Pima': (dict(name='diabetes', version=1), 'tested_positive', None),
    'Spambase': (dict(name='spambase', version=1), '1', None),
    'Adult': (dict(name='adult', version=2), '>50K', None),
    'Banking': (dict(name='bank-marketing', version=1), '2', None),
    'Heart disease': (dict(name='heart-c', version=1), '>50_1', None),
    'German credit': (dict(name='credit-g', version=1), 'bad', None),
    'Titanic': (dict(name='titanic', version=1), '1', TITANIC),
}
NUMERIC_ONLY = {'Haberman'}   # openml stores its year of operation as a category
DATASETS = ['Banknote', 'Breast cancer', 'Haberman', 'Iris', 'Pima', 'Spambase',
            'Adult', 'Banking', 'Heart disease', 'German credit', 'Titanic']


def load(name):
    '''features (categories as integer codes, numeric standardised), labels, categorical columns'''
    if name in ('Breast cancer', 'Iris'):
        d = load_breast_cancer() if name == 'Breast cancer' else load_iris()
        X, y, cat = d.data.astype(float), (d.target == 0).astype(int), []
    else:
        args, positive, keep = OPENML[name]
        d = fetch_openml(as_frame=True, **args)
        X = d.data if keep is None else d.data[keep]
        ok = X.notna().all(axis=1)
        X, y = X[ok], (d.target[ok].astype(str) == positive).to_numpy().astype(int)
        is_cat = [str(t) in ('category', 'object', 'str', 'string') for t in X.dtypes]
        cat = [] if name in NUMERIC_ONLY else [i for i, c in enumerate(is_cat) if c]
        if cat:
            X = X.assign(**{X.columns[i]: OrdinalEncoder().fit_transform(X.iloc[:, [i]].astype(str)).ravel()
                            for i in cat})
        X = X.to_numpy(dtype=float)
    assert 0 < y.mean() < 1, name
    if len(X) > MAX_ROWS:
        keep = np.random.RandomState(0).choice(len(X), MAX_ROWS, replace=False)
        X, y = X[keep], y[keep]
    return X, y, cat


def terms(model, x, num, cat):
    '''each original feature's additive term in the log-odds; a categorical feature's is its one-hot weight'''
    encode, lr = model[0], model[-1]
    z = np.asarray(encode.transform(x[None, :]), dtype=float).ravel()*lr.coef_.ravel()
    out = np.empty(x.size)
    out[num] = z[:len(num)]
    at = len(num)
    if cat:
        for i, levels in zip(cat, encode.named_transformers_['cat'].categories_):
            out[i] = z[at:at + len(levels)].sum()
            at += len(levels)
    assert np.isclose(out.sum() + lr.intercept_[0], model.decision_function(x[None, :])[0])
    return out


def rank(a, b):
    return float(spearmanr(np.abs(a), np.abs(b))[0]) if np.ptp(np.abs(a)) > 0 else float('nan')


def explain(explainer, model, x, shift, space):
    '''lime's coefficient per original feature; the seed is fixed so both spaces see the same samples'''
    explainer.random_state = np.random.RandomState(0)
    explainer.base.random_state = np.random.RandomState(0)
    if explainer.discretizer is not None:
        explainer.discretizer.random_state = np.random.RandomState(0)

    def output(Z):
        log_odds = model.decision_function(Z) + shift
        return log_odds if space == 'log-odds' else expit(log_odds)
    e = explainer.explain_instance(x, output, num_features=x.size, num_samples=N_SAMPLES)
    c = np.zeros(x.size)
    for i, v in e.local_exp[1]:
        c[i] = v
    return c


def run(name):
    X, y, cat = load(name)
    num = [i for i in range(X.shape[1]) if i not in cat]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    scaler = StandardScaler().fit(Xtr[:, num])
    for part in (Xtr, Xte):
        part[:, num] = scaler.transform(part[:, num])
    encode = ColumnTransformer([('num', 'passthrough', num),
                                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat)])
    model = make_pipeline(encode, LogisticRegression(max_iter=10000)).fit(Xtr, ytr)
    rows = []
    for binned in (True, False):
        explainer = LimeTabularExplainer(Xtr, mode='regression', categorical_features=cat,
                                         discretize_continuous=binned, random_state=0)
        for q, x in enumerate(Xte[:N_POINTS]):
            truth = terms(model, x, num, cat)
            for space in ('probability', 'log-odds'):
                for shift, constant in SHIFTS.items():
                    c = explain(explainer, model, x, constant, space)
                    contribution = c.copy()
                    if not binned:     # a raw coefficient is a slope; the truth is a slope times the value
                        contribution[num] *= x[num]
                    rows.append(dict(
                        dataset=name, binned=binned, space=space, shift=shift, point=q,
                        rank=rank(contribution, truth), size=float(np.linalg.norm(c)),
                        rank_numeric=rank(contribution[num], truth[num]) if len(num) > 1 else float('nan'),
                        p=float(expit(model.decision_function(x[None, :])[0] + constant))))
    return dict(n=len(X), d=X.shape[1], categorical=len(cat), accuracy=float(model.score(Xte, yte)),
                positive_share=float(y.mean()), rows=rows)


if __name__ == '__main__':
    out = paths.results(sys.argv[1] if len(sys.argv) > 1 else 'results_binning.json')
    results = json.load(open(out)) if os.path.exists(out) else {}
    for name in DATASETS:
        if name in results:
            continue
        results[name] = run(name)
        with open(out, 'w') as f:
            json.dump(results, f)
        r = results[name]
        print(f"{name}: d={r['d']} categorical={r['categorical']} accuracy={r['accuracy']:.2f}", flush=True)
