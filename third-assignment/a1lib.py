"""Helper functions and feature builders copied from the earlier pipeline notebook."""
# functions and settings copied from the earlier pipeline notebook; sets_clean.csv copied into data/
A1_DIR = ''
import os, sys, subprocess, json

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

from sklearn.dummy import DummyRegressor

from sklearn.linear_model import LinearRegression

from sklearn.neighbors import KNeighborsRegressor

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.impute import SimpleImputer

from sklearn.model_selection import GroupKFold, GridSearchCV, train_test_split

from sklearn.inspection import permutation_importance

import warnings

warnings.filterwarnings('ignore')

SEED = 156

HOLDOUT_START = pd.Timestamp('2026-07-05')

MIN_REPS, MAX_REPS = 1, 30

EPLEY_DIVISOR = 30

NICE_NAMES = {'const_mean': 'predict the mean', 'repeat_last': 'repeat last session', 'inv_epley': 'inverse Epley',
              'linreg': 'linear regression', 'knn': 'kNN', 'tree': 'regression tree', 'rf': 'random forest',
              'hgb': 'gradient boosting'}

def clip_reps(pred):
    """Clip predictions to a possible rep count.

    Args:
        pred: predicted reps.

    Returns:
        array or Series, pred clipped to [MIN_REPS, MAX_REPS].
    """
    return np.clip(pred, MIN_REPS, MAX_REPS)

def read_clean_sets():
    """Read the cleaned sets with session timestamp and row id.

    Returns:
        DataFrame, all cleaned sets, including the holdout rows.
    """
    sets = pd.read_csv(A1_DIR + 'data/sets_clean.csv')
    sets['date'] = pd.to_datetime(sets['date'])
    sets['sess_ts'] = pd.to_datetime(sets.session_id.str.split('_', n=1).str[1], format='ISO8601')
    sets['row_id'] = np.arange(len(sets))
    return sets

def load_dev():
    """Load the cleaned sets before the holdout start.

    Returns:
        DataFrame, development rows only; holdout rows never leave this function.
    """
    sets = read_clean_sets()
    return sets[sets.date < HOLDOUT_START].copy()

def epley_reps(weight, e1rm):
    """Inverse Epley rep estimate.

    Args:
        weight: weight on the bar in lb.
        e1rm: estimated one-rep max in lb.

    Returns:
        array or Series, reps clipped to 1 to 30.
    """
    return clip_reps(EPLEY_DIVISOR * (e1rm / weight - 1))

def add_session_order(sets):
    """Number sessions by timestamp and count earlier sets in each session.

    Args:
        sets: cleaned sets.

    Returns:
        DataFrame, sets with sess_num, days_since_any, n_earlier_sets_session, is_drop and e1rm.
    """
    sessions = sets.groupby('session_id').agg(sess_ts=('sess_ts', 'first'), date=('date', 'first')).reset_index()
    sessions = sessions.sort_values(['sess_ts', 'session_id']).reset_index(drop=True)
    sessions['sess_num'] = np.arange(len(sessions))
    sessions['days_since_any'] = sessions.date.diff().dt.days
    sets = sets.merge(sessions[['session_id', 'sess_num', 'days_since_any']], on='session_id')
    sets = sets.sort_values(['sess_num', 'row_id']).reset_index(drop=True)
    sets['n_earlier_sets_session'] = sets.groupby('sess_num').cumcount()
    sets['is_drop'] = (sets.set_type == 'drop').astype(int)
    sets['e1rm'] = sets.weight_lb * (1 + sets.reps / EPLEY_DIVISOR)
    return sets

def lift_history(sets):
    """Summarize earlier sessions of each lift, shifted so a session never sees itself.

    Args:
        sets: output of add_session_order.

    Returns:
        DataFrame, one row per (sess_num, exercise) with the history columns.
    """
    summary = dict(top_w=('weight_lb', 'max'), best_e1=('e1rm', 'max'), mean_reps=('reps', 'mean'), first_reps=('reps', 'first'))
    per_lift = sets.groupby(['sess_num', 'exercise']).agg(date=('date', 'first'), **summary).reset_index()
    per_lift_no_drops = sets[sets.is_drop == 0].groupby(['sess_num', 'exercise']).agg(**summary)
    per_lift = per_lift.set_index(['sess_num', 'exercise'])
    per_lift.update(per_lift_no_drops)
    per_lift = per_lift.reset_index().sort_values(['exercise', 'sess_num']).reset_index(drop=True)

    by_lift = per_lift.groupby('exercise')
    per_lift['best_prev'] = by_lift.best_e1.transform(lambda s: s.shift(1).cummax())
    per_lift['last3_e1'] = by_lift.best_e1.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    per_lift['last_top_w'] = by_lift.top_w.shift(1)
    per_lift['last_mean_reps'] = by_lift.mean_reps.shift(1)
    per_lift['last_first_reps'] = by_lift.first_reps.shift(1)
    per_lift['ex_hist_mean_reps'] = by_lift.mean_reps.transform(lambda s: s.shift(1).expanding().mean())
    per_lift['n_prev_sess'] = by_lift.cumcount()
    per_lift['days_since_ex'] = by_lift.date.diff().dt.days
    history_cols = ['best_prev', 'last3_e1', 'last_top_w', 'last_mean_reps', 'last_first_reps', 'ex_hist_mean_reps',
                    'n_prev_sess', 'days_since_ex']
    return per_lift[['sess_num', 'exercise'] + history_cols]

def add_ratio_features(sets):
    """Add log weight, log ratios to history, log day gaps and the Epley guess.

    Args:
        sets: sets merged with lift_history.

    Returns:
        DataFrame, the same frame with the ratio features and has_hist.
    """
    weight = sets.weight_lb
    sets['logw'] = np.log(weight)
    sets['log_rel_best'] = np.log(weight / sets.best_prev)
    sets['log_rel_last3'] = np.log(weight / sets.last3_e1)
    sets['log_rel_lastw'] = np.log(weight / sets.last_top_w)
    sets['log_days_ex'] = np.log1p(sets.days_since_ex)
    sets['log_days_any'] = np.log1p(sets.days_since_any.fillna(0))
    sets['log_nprev'] = np.log1p(sets.n_prev_sess)
    sets['epley_last3'] = epley_reps(weight, sets.last3_e1)
    sets['has_hist'] = sets.last_mean_reps.notna().astype(int)
    return sets

def build_features(df):
    """Build past-only features for every set.

    Args:
        df: cleaned sets in any row order.

    Returns:
        DataFrame, copy of df with the FEATS columns plus has_hist, sorted by session and row.
    """
    sets = add_session_order(df.copy())
    sets = sets.merge(lift_history(sets), on=['sess_num', 'exercise'], how='left')
    sets = sets.sort_values(['sess_num', 'row_id']).reset_index(drop=True)
    return add_ratio_features(sets)

FEATS = ['logw', 'set_idx', 'n_earlier_sets_session', 'log_rel_best', 'log_rel_last3', 'log_rel_lastw', 'last_mean_reps',
         'last_first_reps', 'ex_hist_mean_reps', 'log_days_ex', 'log_days_any', 'log_nprev', 'epley_last3']

KNN_GRID = {'kneighborsregressor__n_neighbors': [5, 15, 30, 60]}

TREE_GRID = {'decisiontreeregressor__max_depth': [3, 5, 8, 12], 'decisiontreeregressor__min_samples_leaf': [10, 30]}

HGB_SETTINGS = dict(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=30, random_state=SEED)

ROLLING_STARTS = ['2023-07-01', '2024-01-01', '2024-07-01', '2025-01-01', '2025-07-01', '2026-01-01']

FOLD_MONTHS = 6

def within1(y, pred):
    """Mark predictions within one rep of the truth after clipping and rounding.

    Args:
        y: true reps.
        pred: predicted reps.

    Returns:
        array of float, 1.0 where the rounded prediction is within one rep, else 0.0.
    """
    return (np.abs(np.round(clip_reps(pred)) - y) <= 1).astype(float)

def median_imputer():
    """Median imputer for missing history features.

    Returns:
        SimpleImputer, unfitted imputer with strategy median.
    """
    return SimpleImputer(strategy='median')

def models():
    """Create fresh, unfitted models keyed by short name.

    Returns:
        dict, name to estimator. kNN and the tree are tuned with GroupKFold(3) by session when fitted.
    """
    return {
        'const_mean': DummyRegressor(),
        'linreg': make_pipeline(median_imputer(), LinearRegression()),
        'knn': GridSearchCV(make_pipeline(median_imputer(), StandardScaler(), KNeighborsRegressor()),
                            KNN_GRID, cv=GroupKFold(3), scoring='neg_mean_absolute_error'),
        'tree': GridSearchCV(make_pipeline(median_imputer(), DecisionTreeRegressor(random_state=SEED)),
                             TREE_GRID, cv=GroupKFold(3), scoring='neg_mean_absolute_error'),
        'rf': make_pipeline(median_imputer(), RandomForestRegressor(n_estimators=200, min_samples_leaf=10, max_features=0.5,
                                                                    random_state=SEED, n_jobs=-1)),
        'hgb': HistGradientBoostingRegressor(**HGB_SETTINGS),
    }

def splits(df, kind):
    """Yield train and test indices for one split scheme.

    Args:
        df: model rows.
        kind: 'random 80/20', 'group5 (session)' or 'rolling (6 folds)'.

    Yields:
        (int, array, array), fold number, train indices and test indices.
    """
    if kind == 'random 80/20':
        train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED)
        yield 0, train_idx, test_idx
    elif kind == 'group5 (session)':
        for fold, (train_idx, test_idx) in enumerate(GroupKFold(5).split(df, groups=df.session_id)):
            yield fold, train_idx, test_idx
    elif kind == 'rolling (6 folds)':
        for fold, start in enumerate(ROLLING_STARTS):
            start = pd.Timestamp(start)
            end = min(start + pd.DateOffset(months=FOLD_MONTHS), HOLDOUT_START)
            train_idx = np.where(df.date < start)[0]
            test_idx = np.where((df.date >= start) & (df.date < end))[0]
            yield fold, train_idx, test_idx

def run(df, kind, feature_cols=FEATS, which=None):
    """Fit every model on each fold of one split and collect test predictions.

    Args:
        df: model rows.
        kind: split name from SPLITS.
        feature_cols: feature columns.
        which: models to fit, None means all.

    Returns:
        DataFrame, one row per test set with reps, fold and clipped predictions, including repeat_last and inv_epley.
    """
    fold_preds = []
    for fold, train_idx, test_idx in splits(df, kind):
        X_train, X_test = df.iloc[train_idx][feature_cols], df.iloc[test_idx][feature_cols]
        y_train = df.reps.iloc[train_idx]
        pred = df.iloc[test_idx][['row_id', 'session_id', 'date', 'exercise', 'reps', 'is_drop', 'set_idx']].copy()
        pred['fold'] = fold
        pred['repeat_last'] = df.last_mean_reps.iloc[test_idx].values
        pred['inv_epley'] = df.epley_last3.iloc[test_idx].fillna(df.last_mean_reps.iloc[test_idx]).values
        for name, model in models().items():
            if which and name not in which:
                continue
            if isinstance(model, GridSearchCV):
                model.fit(X_train, y_train, groups=df.session_id.iloc[train_idx])
                pred[name + '_param'] = str(model.best_params_)   # only printed below
            else:
                model.fit(X_train, y_train)
            pred[name] = model.predict(X_test)
        fold_preds.append(pred)
    preds = pd.concat(fold_preds, ignore_index=True)
    for col in ['repeat_last', 'inv_epley'] + [name for name in models() if name in preds]:
        preds[col] = clip_reps(preds[col])
    return preds

SPLITS = ['random 80/20', 'group5 (session)', 'rolling (6 folds)']

MODELS = ['const_mean', 'repeat_last', 'inv_epley', 'linreg', 'knn', 'tree', 'rf', 'hgb']

N_BOOT = 2000

def boot(preds, a, b, kind='mae', n_boot=N_BOOT):
    """Paired session bootstrap of model a minus model b.

    Args:
        preds: predictions with reps and session_id.
        a: first prediction column.
        b: second prediction column, subtracted from a.
        kind: 'mae' for absolute errors, anything else for within-1 hits.
        n_boot: number of session resamples.

    Returns:
        tuple of float, mean difference, 2.5th percentile and 97.5th percentile.
    """
    y = preds.reps.values
    if kind == 'mae':
        diff = np.abs(preds[a].values - y) - np.abs(preds[b].values - y)
    else:
        diff = within1(y, preds[a].values) - within1(y, preds[b].values)
    session_codes, sessions = pd.factorize(preds.session_id)
    diff_sum_per_session = np.bincount(session_codes, weights=diff)
    sets_per_session = np.bincount(session_codes).astype(float)
    resampled = np.random.default_rng(SEED).integers(0, len(sessions), (n_boot, len(sessions)))
    # mean over all sets in the resampled sessions = sum of diffs / number of sets
    boot_means = diff_sum_per_session[resampled].sum(1) / sets_per_session[resampled].sum(1)
    return diff.mean(), np.percentile(boot_means, 2.5), np.percentile(boot_means, 97.5)

def fmt_ci(mean_diff, lo, hi, digits):
    """Format a difference and its interval as text.

    Args:
        mean_diff: mean difference.
        lo: lower interval end.
        hi: upper interval end.
        digits: decimals to show.

    Returns:
        str, text like "+0.12 [+0.05, +0.20]".
    """
    return f'{mean_diff:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]'
