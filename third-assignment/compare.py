"""Bench only rep prediction. Earlier pipeline models (same features and settings) vs the lifter model.

Also refits the learned class models with prev_rel_vol added (the fatigue input the lifter model gets).
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import GridSearchCV
import a1lib
from a1lib import models, boot, fmt_ci, within1, clip_reps, FEATS, ROLLING_STARTS, FOLD_MONTHS, HOLDOUT_START

bench = pd.read_csv('results/bench_sets.csv', parse_dates=['date'])


def lifter_pred(theta, df):
    """r = a (E exp(-phi V) / w - 1)^b, clipped to 1..30."""
    a, b, phi = theta
    E = df.last3_e1.values * np.exp(-phi * df.prev_rel_vol.values)
    return np.clip(a * np.maximum(E / df.weight_lb.values - 1, 1e-3) ** b, 1, 30)


def lifter_fit(df):
    """Robust least squares fit of (a, b, phi)."""
    return least_squares(lambda th: lifter_pred(th, df) - df.reps.values, x0=[30, 1, 0.05],
                         bounds=([1, 0.2, 0], [100, 3, 1]), loss='soft_l1').x


def predict_all(train, test):
    """Fit every class model (and the same models with prev_rel_vol added) on train, return predictions plus the lifter model on test."""
    pred = test[['session_id', 'date', 'reps']].copy()
    pred['repeat_last'] = clip_reps(test.last_mean_reps.values)
    pred['inv_epley'] = clip_reps(test.epley_last3.fillna(test.last_mean_reps).values)
    for name, model in models().items():
        if isinstance(model, GridSearchCV):
            model.fit(train[FEATS], train.reps, groups=train.session_id)
        else:
            model.fit(train[FEATS], train.reps)
        pred[name] = clip_reps(model.predict(test[FEATS]))
    pred['lifter'] = lifter_pred(lifter_fit(train), test)
    feats2 = FEATS + ['prev_rel_vol']
    for name, model in models().items():
        if name == 'const_mean':
            continue
        if isinstance(model, GridSearchCV):
            model.fit(train[feats2], train.reps, groups=train.session_id)
        else:
            model.fit(train[feats2], train.reps)
        pred[name + '+vol'] = clip_reps(model.predict(test[feats2]))
    return pred


NAMES = ['const_mean', 'repeat_last', 'inv_epley', 'linreg', 'knn', 'tree', 'rf', 'hgb', 'lifter',
         'linreg+vol', 'knn+vol', 'tree+vol', 'rf+vol', 'hgb+vol']


def table(pred, label):
    """Per model MAE, within one rep rate and session bootstrap differences against repeat_last and the lifter model."""
    rows = []
    for n in NAMES:
        row = dict(split=label, model=n, MAE=round(np.abs(pred[n] - pred.reps).mean(), 3),
                   within1=round(within1(pred.reps.values, pred[n].values).mean(), 3))
        for ref in ['repeat_last', 'lifter']:
            row['MAE diff vs ' + ref] = '-' if n == ref else fmt_ci(*boot(pred, n, ref), 2)
        rows.append(row)
    return pd.DataFrame(rows)


dev = bench[bench.split == 'dev']
folds = []
for k, start in enumerate(ROLLING_STARTS):
    start = pd.Timestamp(start)
    end = min(start + pd.DateOffset(months=FOLD_MONTHS), HOLDOUT_START)
    tr, te = dev[dev.date < start], dev[(dev.date >= start) & (dev.date < end)]
    if len(te) == 0 or len(tr) < 30:
        print('skip fold', k, len(tr), len(te))
        continue
    p = predict_all(tr, te)
    p['fold'] = k
    folds.append(p)
roll = pd.concat(folds)
hold = predict_all(dev, bench[bench.split == 'holdout'])
print('rolling dev folds: sets', len(roll), 'sessions', roll.session_id.nunique())
print('holdout: sets', len(hold), 'sessions', hold.session_id.nunique(), '(same window as A1 final test, already opened in A1)')
out = pd.concat([table(roll, 'bench rolling dev (6 folds)'), table(hold, 'bench holdout 2026-07-05+')])
pd.set_option('display.width', 220)
print(out.to_string(index=False))
out.to_csv('results/class_vs_lifter.csv', index=False)
