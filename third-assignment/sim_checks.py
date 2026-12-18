"""Check calibrated simulator repetition counts and grip 1RMs against the fitted lifter curve."""
import numpy as np
import pandas as pd
import sim

env = sim.Bench()
print('tau_sh %.1f Nm per arm' % env.tau_sh)
reps = []
for L in [135, 175, 215, 245, 265]:
    o = sim.Bench(load_lb=L).run(sim.DEFAULT)
    p = L / sim.P['e1rm_end'][0]
    reps.append(o['reps'])
    print(f'load {L} lb (p={p:.2f}): sim reps {o["reps"]}, fitted curve {sim.reps_curve(p, env.a, env.b):.1f}, '
          f'first rep vel {o["first_vel"]:.2f} m/s, mean power {o["mean_power"]:.0f} W')
print('consistency check, heavier load -> fewer or equal reps:', all(reps[i] >= reps[i + 1] for i in range(4)))
roms = []
for g in [1.0, 1.4, 1.8, 2.2]:
    a = sim.DEFAULT.copy(); a[2] = g
    x, y, dz = sim.path(a)
    roms.append(y[-1] - y[0])
    print(f'grip {g}x: ROM {100 * roms[-1]:.1f} cm')
print('check wider grip -> shorter ROM:', all(roms[i] > roms[i + 1] for i in range(3)))
rows = []
for name, a in sim.TECHNIQUES.items():
    o = env.run(a)
    o['technique'] = name
    rows.append(o)
t = pd.DataFrame(rows).set_index('technique')
print(t[['reps', 'rom', 'one_rm_lb', 'mean_power', 'stress', 'r_power', 'r_reps', 'r_stress', 'reward']].round(3))
