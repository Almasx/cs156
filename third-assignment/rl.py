"""Optimizers over the 5D technique (one step MDP): random, grid, CEM, REINFORCE, surrogate (A1 RF / kNN)."""
import itertools
import numpy as np
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sim

BUDGET = 512
SEEDS = [0, 1, 2, 3, 4]
TUNE_SEEDS = [100, 101, 102, 103, 104]
EVAL_EVERY = 64
QS = np.exp(norm.ppf((np.arange(8) + 0.5) / 8) * sim.P['readiness_sd_log'])
CEM_DEFAULT = dict(pop=32, elite=6, alpha=0.7)
RF_DEFAULT = dict(lr=0.05, sd0=0.3, batch=32, squash=False)


def expected(u, weights=(1, 1, 1), full=False):
    """Expected reward of a technique over 8 readiness quantiles (not counted in the budget)."""
    ev = sim.Bench(weights=weights)
    a = sim.unit_to_action(u)
    outs = [ev.run(a, readiness=q) for q in QS]
    if full:
        return {k: float(np.mean([o[k] for o in outs])) for k in outs[0]}
    return float(np.mean([o['reward'] for o in outs]))


def random_search(env, rng, curve, budget=BUDGET, **kw):
    """Uniform samples in the unit box, keep the best by observed reward; logs expected reward of the best so far."""
    best_u, best_r = None, -np.inf
    for i in range(budget):
        u = rng.random(5)
        r = env.run(sim.unit_to_action(u), rng)['reward']
        if r > best_r:
            best_u, best_r = u, r
        if (i + 1) % EVAL_EVERY == 0:
            curve.append((i + 1, expected(best_u, env.w)))
    return best_u


def grid_search(env, rng, curve, budget=BUDGET, **kw):
    """4 levels on four actions and 2 on the speed cap (512 points) in random order; keep the best by observed reward."""
    levels = [np.linspace(0.125, 0.875, 4)] * 4 + [np.array([0.25, 0.75])]
    pts = np.array(list(itertools.product(*levels)))
    pts = pts[rng.permutation(len(pts))]
    best_u, best_r = None, -np.inf
    for i, u in enumerate(pts[:budget]):
        r = env.run(sim.unit_to_action(u), rng)['reward']
        if r > best_r:
            best_u, best_r = u, r
        if (i + 1) % EVAL_EVERY == 0:
            curve.append((i + 1, expected(best_u, env.w)))
    return best_u


def cem(env, rng, curve, budget=BUDGET, pop=32, elite=6, alpha=0.7, **kw):
    """Cross entropy method: sample pop, keep elite, smooth mean and sd toward the elite."""
    mu, sd = np.full(5, 0.5), np.full(5, 0.3)
    calls, next_eval = 0, EVAL_EVERY
    while calls + pop <= budget:
        us = np.clip(mu + sd * rng.standard_normal((pop, 5)), 0, 1)
        rs = np.array([env.run(sim.unit_to_action(u), rng)['reward'] for u in us])
        calls += pop
        top = us[np.argsort(rs)[-elite:]]
        mu = alpha * top.mean(0) + (1 - alpha) * mu
        sd = alpha * top.std(0) + (1 - alpha) * sd + 0.01
        while calls >= next_eval:
            curve.append((next_eval, expected(mu, env.w)))
            next_eval += EVAL_EVERY
    return mu


def reinforce(env, rng, curve, budget=BUDGET, lr=0.05, sd0=0.3, batch=32, squash=False, **kw):
    """Gaussian policy gradient with batch mean baseline, normalised advantages and Adam."""
    mu, log_sd = np.full(5, 0.0 if squash else 0.5), np.full(5, np.log(sd0))
    m, v = np.zeros(10), np.zeros(10)
    calls, step, next_eval = 0, 0, EVAL_EVERY
    while calls + batch <= budget:
        sd = np.exp(log_sd)
        eps = rng.standard_normal((batch, 5))
        us = mu + sd * eps
        acts = 1 / (1 + np.exp(-us)) if squash else us
        rs = np.array([env.run(sim.unit_to_action(u), rng)['reward'] for u in acts])
        calls += batch
        adv = (rs - rs.mean()) / (rs.std() + 1e-8)
        g = np.concatenate([(adv[:, None] * eps / sd).mean(0), (adv[:, None] * (eps ** 2 - 1)).mean(0)])
        step += 1
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        upd = lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        mu = mu + upd[:5] if squash else np.clip(mu + upd[:5], -0.2, 1.2)
        log_sd = np.clip(log_sd + upd[5:], np.log(0.02), np.log(2.0 if squash else 0.5))
        mean_u = 1 / (1 + np.exp(-mu)) if squash else np.clip(mu, 0, 1)
        while calls >= next_eval:
            curve.append((next_eval, expected(mean_u, env.w)))
            next_eval += EVAL_EVERY
    return mean_u


def surrogate(env, rng, curve, budget=BUDGET, model='rf', **kw):
    """Spend the budget on uniform samples, fit an A1 class model to reward, return its argmax."""
    U = rng.random((budget, 5))
    R = np.array([env.run(sim.unit_to_action(u), rng)['reward'] for u in U])
    cand = rng.random((20000, 5))
    best = None
    for n in range(EVAL_EVERY, budget + 1, EVAL_EVERY):
        if model == 'rf':
            m = RandomForestRegressor(n_estimators=200, min_samples_leaf=10, max_features=0.5, random_state=156)
        else:
            m = GridSearchCV(make_pipeline(StandardScaler(), KNeighborsRegressor()),
                             {'kneighborsregressor__n_neighbors': [5, 15, 30, 60]}, cv=KFold(3))
            if n < 120:
                m = make_pipeline(StandardScaler(), KNeighborsRegressor(5))
        m.fit(U[:n], R[:n])
        allc = np.vstack([cand, U[:n]])
        best = allc[np.argmax(m.predict(allc))]
        curve.append((n, expected(best, env.w)))
    return best


METHODS = {'random search': random_search, 'grid search': grid_search, 'CEM': cem, 'REINFORCE': reinforce,
           'surrogate RF': lambda e, r, c, **kw: surrogate(e, r, c, model='rf', **kw),
           'surrogate kNN': lambda e, r, c, **kw: surrogate(e, r, c, model='knn', **kw)}


def job(args):
    """(method, seed, kwargs, weights, budget) -> (method, seed, curve, u, calls)."""
    name, seed, kw, weights, budget = args
    env = sim.Bench(weights=weights)
    curve = []
    u = METHODS[name](env, np.random.default_rng(1000 + seed), curve, budget=budget, **kw)
    return name, seed, curve, np.asarray(u).tolist(), env.calls
