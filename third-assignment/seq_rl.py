"""Sequential version: choose eccentric time and concentric speed cap rep by rep.

State = (1, reps done / 10, log(capacity / capacity needed)). Path and grip fixed at the textbook technique.
Per rep reward r_t = P_t / 5000 + 0.1 - S_t / 10. REINFORCE with returns to go, a per step baseline and Adam.
Compared with the textbook tempo and with the best fixed tempo found by CEM, same budget of 512 sets.
"""
import numpy as np
import pandas as pd
from multiprocessing import Pool
import rl
import sim

LO, HI = np.array([0.4, 0.2]), np.array([3.0, 1.5])
START = np.minimum(sim.DEFAULT[3:5], HI - 0.05)  # textbook tempo, nudged inside the bounds so the logit is finite
BUDGET, BATCH = 512, 16


def episode(env, policy, rng, readiness=None):
    """One set. policy(state, rng) returns (tempo, noise); each rep gives (state, action, noise, reward). State is internal to the simulator."""
    if readiness is None:
        readiness = np.exp(rng.normal(0, env.noise_sd))
    base = sim.DEFAULT.copy()
    y, f, d_sh, cmin, lam = env.setup(base, readiness)
    cap, n, traj = readiness, 0, []
    while n < 30 and cap >= cmin:
        s = np.array([1.0, n / 10, np.log(cap / cmin)])
        z, extra = policy(s, rng)
        tempo = LO + (HI - LO) / (1 + np.exp(-z))
        act = base.copy()
        act[3], act[4] = tempo
        r = env.rep(act, y, f, d_sh, cap, lam)
        if r is None:
            break
        traj.append((s, z, extra, r['power'] / 5000 + 0.1 - r['stress'] / 10, tempo))
        cap = r['cap']
        n += 1
    return traj


def evaluate(policy_mean):
    """Expected return of a deterministic policy over the 8 readiness quantiles."""
    env = sim.Bench()
    rets = [sum(t[3] for t in episode(env, lambda s, r: (policy_mean(s), None), None, q)) for q in rl.QS]
    return float(np.mean(rets))


def seq_reinforce(seed, lr=0.03, sd0=0.5):
    """Linear Gaussian policy on the 3 dimensional state, returns to go with a per step baseline, Adam. Returns (curve, weights)."""
    rng = np.random.default_rng(1000 + seed)
    env = sim.Bench()
    Wt, log_sd = np.zeros((2, 3)), np.full(2, np.log(sd0))
    Wt[:, 0] = np.log((START - LO) / (HI - START))
    m, v = np.zeros(8), np.zeros(8)
    curve, sets, step = [], 0, 0
    while sets < BUDGET:
        batch = []
        for _ in range(BATCH):
            sd = np.exp(log_sd)
            batch.append(episode(env, lambda s, r: (Wt @ s + sd * (e := r.standard_normal(2)), e), rng))
        sets += BATCH
        T = max(len(t) for t in batch)
        G = [np.cumsum([x[3] for x in t][::-1])[::-1] for t in batch]
        base = np.array([np.mean([g[i] for g in G if len(g) > i]) for i in range(T)])
        advs = np.concatenate([g - base[:len(g)] for g in G]) if T else np.zeros(1)
        scale = advs.std() + 1e-8
        gW, gS, cnt = np.zeros((2, 3)), np.zeros(2), 0
        sd = np.exp(log_sd)
        for t, g in zip(batch, G):
            for i, (s, z, eps, _, _) in enumerate(t):
                a = (g[i] - base[i]) / scale
                gW += a * np.outer(eps / sd, s)
                gS += a * (eps ** 2 - 1)
                cnt += 1
        grad = np.concatenate([gW.ravel(), gS]) / max(cnt, 1)
        step += 1
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        upd = lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        Wt += upd[:6].reshape(2, 3)
        log_sd = np.clip(log_sd + upd[6:], np.log(0.05), np.log(1.5))
        if sets % 64 == 0:
            W_now = Wt.copy()
            curve.append((sets, evaluate(lambda s: W_now @ s)))
    return curve, Wt


def fixed_cem(seed):
    """CEM over a single (eccentric time, speed cap) used for every rep; same 512 set budget."""
    rng = np.random.default_rng(1000 + seed)
    env = sim.Bench()
    mu, sd = np.zeros(2), np.full(2, 1.0)
    curve, sets = [], 0
    while sets < BUDGET:
        zs = mu + sd * rng.standard_normal((32, 2))
        rs = np.array([sum(t[3] for t in episode(env, lambda s, r, z=z: (z, None), rng)) for z in zs])
        sets += 32
        top = zs[np.argsort(rs)[-6:]]
        mu = 0.7 * top.mean(0) + 0.3 * mu
        sd = 0.7 * top.std(0) + 0.3 * sd + 0.01
        if sets % 64 == 0:
            mm = mu.copy()
            curve.append((sets, evaluate(lambda s: mm)))
    return curve, mu


def job(a):
    """Pool worker. a = (kind, seed, kwargs) with kind seq or fixed."""
    kind, seed, kw = a
    return (kind, seed, kw) + (seq_reinforce(seed, **kw) if kind == 'seq' else fixed_cem(seed))


if __name__ == '__main__':
    z_def = np.log((START - LO) / (HI - START))
    print('textbook tempo (2.0 s down, 1.45 m/s cap) expected return %.3f' % evaluate(lambda s: z_def))
    grid = [dict(lr=lr, sd0=sd0) for lr in [0.01, 0.03, 0.1] for sd0 in [0.3, 0.6]]
    with Pool(8) as pool:
        tr = pool.map(job, [('seq', s, kw) for kw in grid for s in rl.TUNE_SEEDS])
        t = pd.DataFrame([dict(**kw, seed=s, ret=c[-1][1]) for _, s, kw, c, _ in tr])
        summ = t.groupby(['lr', 'sd0']).ret.agg(['mean', 'std']).sort_values('mean', ascending=False)
        print('sequential REINFORCE tuning (seeds 100 to 104)')
        print(summ.round(3))
        best = dict(zip(['lr', 'sd0'], summ.index[0]))
        out = pool.map(job, [('seq', s, best) for s in rl.SEEDS] + [('fixed', s, {}) for s in rl.SEEDS])
    rows, fin = [], []
    for kind, s, kw, c, par in out:
        for k, r in c:
            rows.append(dict(method='sequential REINFORCE' if kind == 'seq' else 'best fixed tempo (CEM)', seed=s, sets=k, ret=r))
    c = pd.DataFrame(rows)
    c.to_csv('results/seq_curves.csv', index=False)
    f = c[c.sets == BUDGET].groupby('method').ret.agg(['mean', 'std', 'min'])
    print('chosen', best)
    print('expected return after 512 sets, seeds 0 to 4')
    print(f.round(3))
    env = sim.Bench()
    seqW = [par for kind, s, kw, cc, par in out if kind == 'seq']
    tr_rows = []
    for k, Wt in enumerate(seqW):
        for (s, z, _, r, tempo) in episode(env, lambda s, r, Wt=Wt: (Wt @ s, None), None, 1.0):
            tr_rows.append(dict(seed=k, rep=int(round(s[1] * 10)) + 1, ecc_s=tempo[0], conc_vmax=tempo[1], reward=r))
    tdf = pd.DataFrame(tr_rows)
    tdf.to_csv('results/seq_policy_reps.csv', index=False)
    print('learned per rep tempo at average readiness (mean over seeds)')
    print(tdf.groupby('rep')[['ecc_s', 'conc_vmax', 'reward']].mean().round(3).to_string())
