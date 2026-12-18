"""Tune CEM (9 combos) and REINFORCE (48 combos) on tuning seeds, then report all methods on seeds 0 to 4."""
import itertools, json
import numpy as np
import pandas as pd
from multiprocessing import Pool
import rl
import sim

W = (1.0, 1.0, 1.0)
CEM_GRID = [dict(pop=p, elite=max(2, int(round(p * f))), alpha=0.7) for p, f in itertools.product([16, 32, 64], [0.1, 0.2, 0.3])]
RF_GRID = [dict(lr=a, sd0=b, batch=c, squash=d) for a, b, c, d in
           itertools.product([0.01, 0.03, 0.1, 0.3], [0.1, 0.2, 0.4], [16, 32], [False, True])]


def tune(pool, name, grid):
    """Run one method for every setting in grid on the tuning seeds; return results table."""
    jobs = [(name, s, kw, W, rl.BUDGET) for kw in grid for s in rl.TUNE_SEEDS]
    res = pool.map(rl.job, jobs)
    rows = [dict(**kw, seed=s, reward=c[-1][1]) for (n, s, c, u, calls), (_, _, kw, _, _) in zip(res, jobs)]
    t = pd.DataFrame(rows)
    keys = list(grid[0].keys())
    summ = t.groupby(keys).reward.agg(['mean', 'std', 'min']).sort_values('mean', ascending=False)
    print(name, 'tuning, top 5 of', len(summ))
    print(summ.head(5).round(3))
    best = dict(zip(keys, summ.index[0]))
    return {k: (bool(v) if k == 'squash' else (int(v) if k in ('pop', 'elite', 'batch') else float(v))) for k, v in best.items()}, summ


if __name__ == '__main__':
    with Pool(8) as pool:
        cem_best, cs = tune(pool, 'CEM', CEM_GRID)
        rf_best, rs_ = tune(pool, 'REINFORCE', RF_GRID)
        cs.to_csv('results/tuning_cem.csv')
        rs_.to_csv('results/tuning_reinforce.csv')
        print('chosen CEM', cem_best, 'chosen REINFORCE', rf_best)
        json.dump(dict(cem=cem_best, reinforce=rf_best), open('results/tuned_settings.json', 'w'), indent=1)
        specs = [('random search', {}, 'random search'), ('grid search', {}, 'grid search'),
                 ('CEM', rl.CEM_DEFAULT, 'CEM untuned'), ('CEM', cem_best, 'CEM tuned'),
                 ('REINFORCE', rl.RF_DEFAULT, 'REINFORCE untuned'), ('REINFORCE', rf_best, 'REINFORCE tuned'),
                 ('surrogate RF', {}, 'surrogate random forest'), ('surrogate kNN', {}, 'surrogate kNN')]
        jobs, labels = [], []
        for name, kw, lab in specs:
            for s in rl.SEEDS:
                jobs.append((name, s, kw, W, rl.BUDGET))
                labels.append(lab)
        for name, kw, lab in [('CEM', cem_best, 'CEM tuned 2048'), ('REINFORCE', rf_best, 'REINFORCE tuned 2048')]:
            for s in rl.SEEDS:
                jobs.append((name, s, kw, W, 2048))
                labels.append(lab)
        res = pool.map(rl.job, jobs)
    curves, fin = [], []
    for lab, (n, s, c, u, calls) in zip(labels, res):
        for k, r in c:
            curves.append(dict(method=lab, seed=s, calls=k, exp_reward=r))
        e = rl.expected(np.array(u), W, full=True)
        fin.append(dict(method=lab, seed=s, sim_calls=calls, **e, **dict(zip(sim.NAMES, sim.unit_to_action(np.array(u))))))
    pd.DataFrame(curves).to_csv('results/rl_curves.csv', index=False)
    fin = pd.DataFrame(fin)
    fin.to_csv('results/rl_final.csv', index=False)
    pd.set_option('display.width', 250)
    print(fin.groupby('method').agg(calls=('sim_calls', 'max'), reward=('reward', 'mean'), sd=('reward', 'std'), worst=('reward', 'min'),
                                    reps=('reps', 'mean'), one_rm=('one_rm_lb', 'mean'), power=('mean_power', 'mean'),
                                    stress=('stress', 'mean')).round(3))
    print(fin.groupby('method')[sim.NAMES].mean().round(3))
    c = pd.DataFrame(curves)
    print('mean expected reward at 64 and 512 calls')
    print(c[c.calls.isin([64, 512])].groupby(['method', 'calls']).exp_reward.mean().unstack().round(3))
    print('REINFORCE tuned 2048 curve', c[c.method == 'REINFORCE tuned 2048'].groupby('calls').exp_reward.mean().round(3).to_dict())
    print('CEM tuned 2048 curve', c[c.method == 'CEM tuned 2048'].groupby('calls').exp_reward.mean().round(3).to_dict())
    rows = []
    for t, a in sim.TECHNIQUES.items():
        e = rl.expected((a - sim.LOW) / (sim.HIGH - sim.LOW), W, full=True)
        rows.append(dict(technique=t, **e))
    tt = pd.DataFrame(rows)
    tt.to_csv('results/named_techniques.csv', index=False)
    print(tt[['technique', 'reward', 'r_power', 'r_reps', 'r_stress', 'reps', 'mean_power', 'one_rm_lb', 'stress']].round(3).to_string(index=False))
