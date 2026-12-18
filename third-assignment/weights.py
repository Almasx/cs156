"""Reward weight sensitivity: CEM (default settings) for several (w_P, w_R, w_S), 5 seeds."""
import numpy as np
import pandas as pd
from multiprocessing import Pool
import rl
import sim

GRID = [(1, 1, 0), (1, 1, 0.25), (1, 1, 0.5), (1, 1, 1), (1, 1, 2), (2, 1, 1), (1, 2, 1)]

if __name__ == '__main__':
    jobs = [('CEM', s, rl.CEM_DEFAULT, w, rl.BUDGET) for w in GRID for s in rl.SEEDS]
    with Pool(8) as pool:
        res = pool.map(rl.job, jobs)
    rows = []
    for (n, s, c, u, calls), (_, _, _, w, _) in zip(res, jobs):
        e = rl.expected(np.array(u), w, full=True)
        tb = rl.expected((sim.DEFAULT - sim.LOW) / (sim.HIGH - sim.LOW), w, full=True)
        rows.append(dict(w=str(w), seed=s, reward=e['reward'], textbook_reward=tb['reward'], reps=e['reps'], power=e['mean_power'],
                         one_rm=e['one_rm_lb'], stress=e['stress'], textbook_reps=tb['reps'], textbook_power=tb['mean_power'],
                         **dict(zip(sim.NAMES, sim.unit_to_action(np.array(u))))))
    d = pd.DataFrame(rows)
    d.to_csv('results/weights.csv', index=False)
    pd.set_option('display.width', 250)
    print(d.groupby('w', sort=False)[['reward', 'textbook_reward', 'reps', 'textbook_reps', 'power', 'textbook_power', 'one_rm', 'stress'] + sim.NAMES].mean().round(3).to_string())
