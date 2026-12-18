"""Print simulated 1RM across five grip widths for the calibrated bench simulator."""
import sim

e = sim.Bench()
for g in [1.0, 1.4, 1.6, 1.7, 2.1]:
    a = sim.DEFAULT.copy()
    a[2] = g
    print('grip', g, 'simulated 1RM lb', round(e.run(a)['one_rm_lb'], 1))
