"""Shoulder ratio sweep 0.8 to 2.4, elbow ratio fitted to my close grip ratio (0.774) or Larsen et al. (0.952).

The close grip ratio has up to two elbow ratio solutions, so the fit is done separately in a low range (0.2 to 1.0)
and a high range (1.0 to 3.0). Plausible = learned 1RM within 10% of 274.2 lb and 1.7x grip 1RM within 10% of default.
"""
import numpy as np
import pandas as pd
from multiprocessing import Pool
import rl
import sim
import sim_calibrate

WIDE = sim.TECHNIQUES['powerlifter wide']
CLOSE = sim.TECHNIQUES['close grip']

if __name__ == '__main__':
    rows = []
    for cg, root in [(0.774, 'low'), (0.774, 'high'), (0.952, 'low'), (0.952, 'high')]:
        for add in np.round(np.arange(0.8, 2.41, 0.2), 1):
            c = sim_calibrate.calibrate(add, None, cg, verbose=False, er_range=(0.2, 1.0) if root == 'low' else (1.0, 3.0))
            with Pool(8) as pool:
                out = pool.map(rl.job, [('CEM', s, rl.CEM_DEFAULT, (1, 1, 1), rl.BUDGET) for s in rl.SEEDS])
            env = sim.Bench()
            acts = np.array([sim.unit_to_action(np.array(u)) for _, _, _, u, _ in out])
            w17 = sim.DEFAULT.copy(); w17[2] = 1.7
            rows.append(dict(close_target=cg, root=root, add_ratio=add, elbow_ratio=sim.ELBOW_RATIO, close_ratio_reached=c['close_ratio_reached'],
                             rmse=c['rmse'], reward=np.mean([o[2][-1][1] for o in out]), grip=acts[:, 2].mean(),
                             touch_x=acts[:, 0].mean(), learned_1rm=np.mean([env.run(a)['one_rm_lb'] for a in acts]),
                             wide_1rm=env.run(WIDE)['one_rm_lb'], grip17_1rm=env.run(w17)['one_rm_lb'], close_1rm=env.run(CLOSE)['one_rm_lb'],
                             default_1rm=env.run(sim.DEFAULT)['one_rm_lb']))
    d = pd.DataFrame(rows)
    d['plausible'] = (d.learned_1rm.between(0.9 * 274.2, 1.1 * 274.2)) & (d.grip17_1rm / d.default_1rm).between(0.9, 1.1) & (d.close_ratio_reached - d.close_target).abs().lt(0.02)
    d.to_csv('results/sweep.csv', index=False)
    print(d.round(3).to_string(index=False))
