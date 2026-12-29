'''
Binned LIME on logistic regressions against the gap between bin means that Garreau and von Luxburg's linear result predicts.

usage:  python check_garreau.py   (writes results/garreau.csv)
'''
# author: Matt Clifford <matt.clifford@bristol.ac.uk>

import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'logit_lime', 'sweeps'))
sys.path.insert(0, os.path.join(HERE, '..', 'logit_lime'))

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
from scipy.stats import truncnorm   # noqa: E402
from sklearn.compose import ColumnTransformer   # noqa: E402
from sklearn.linear_model import LogisticRegression   # noqa: E402
from sklearn.model_selection import train_test_split   # noqa: E402
from sklearn.pipeline import make_pipeline   # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler   # noqa: E402
from lime.lime_tabular import LimeTabularExplainer   # noqa: E402
from sweep_binning import DATASETS, SHIFTS, explain, load, rank, terms   # noqa: E402

warnings.filterwarnings('ignore')
N_POINTS = 30


def bin_means(discretizer, j):
    '''mean of the value lime draws inside each bin of feature j'''
    out = []
    for m, s, lo, hi in zip(discretizer.means[j], discretizer.stds[j], discretizer.mins[j], discretizer.maxs[j]):
        out.append(m if s < 1e-8 or hi <= lo else truncnorm.mean((lo - m)/s, (hi - m)/s, loc=m, scale=s))
    return np.array(out)


def gap_truth(explainer, model, x, num, cat):
    '''each feature's log-odds term in the query's bin minus its mean over the other bins, as lime samples them'''
    encode, lr = model[0], model[-1]
    coef = lr.coef_.ravel()
    code = explainer.discretizer.discretize(x.copy())
    out = np.zeros(x.size)
    for k, j in enumerate(num):
        values = np.array(explainer.feature_values[j]).astype(int)
        freq = np.array(explainer.feature_frequencies[j])
        term = coef[k]*bin_means(explainer.discretizer, j)[values]
        mine = values == int(code[j])
        out[j] = term[mine][0] - (freq[~mine]*term[~mine]).sum()/freq[~mine].sum() if mine.any() and (~mine).any() else 0.0
    at = len(num)
    for j, levels in zip(cat, encode.named_transformers_['cat'].categories_ if cat else []):
        weight = dict(zip(levels, coef[at:at + len(levels)]))
        at += len(levels)
        values = np.array(explainer.feature_values[j])
        freq = np.array(explainer.feature_frequencies[j])
        term = np.array([weight.get(v, 0.0) for v in values])
        mine = values == x[j]
        out[j] = term[mine][0] - (freq[~mine]*term[~mine]).sum()/freq[~mine].sum() if mine.any() and (~mine).any() else 0.0
    return out


def cosine(a, b):
    n = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a @ b/n) if n > 0 else float('nan')


rows = []
for name in DATASETS:
    X, y, cat = load(name)
    num = [i for i in range(X.shape[1]) if i not in cat]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    scaler = StandardScaler().fit(Xtr[:, num])
    for part in (Xtr, Xte):
        part[:, num] = scaler.transform(part[:, num])
    encode = ColumnTransformer([('num', 'passthrough', num),
                                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat)])
    model = make_pipeline(encode, LogisticRegression(max_iter=10000)).fit(Xtr, ytr)
    explainer = LimeTabularExplainer(Xtr, mode='regression', categorical_features=cat,
                                     discretize_continuous=True, random_state=0)
    for q, x in enumerate(Xte[:N_POINTS]):
        value, gap = terms(model, x, num, cat), gap_truth(explainer, model, x, num, cat)
        for space in ('probability', 'log-odds'):
            for shift in ('0', '100'):
                c = explain(explainer, model, x, SHIFTS[shift], space)
                rows.append(dict(dataset=name, categorical=len(cat) > 0, space=space, shift=shift, point=q,
                                 rank_gap=rank(c, gap), cosine_gap=cosine(c, gap),
                                 rank_value=rank(c, value), cosine_value=cosine(c, value),
                                 size_ratio=float(np.linalg.norm(c)/np.linalg.norm(gap)) if np.linalg.norm(gap) > 0 else np.nan))
    print(name, flush=True)
frame = pd.DataFrame(rows)
frame.to_csv(os.path.join(HERE, 'results', 'garreau.csv'), index=False)
pd.set_option('display.width', 200)
print(frame.groupby(['categorical', 'space', 'shift'])[['rank_gap', 'cosine_gap', 'rank_value', 'cosine_value', 'size_ratio']].mean().round(3).to_string())
print(frame.groupby(['space', 'shift'])[['rank_gap', 'cosine_gap', 'rank_value', 'cosine_value', 'size_ratio']].agg(['mean', 'min']).round(3).to_string())
