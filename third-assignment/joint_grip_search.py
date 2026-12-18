"""Grid search over frontal shoulder and elbow strength ratios against Larsen et al. (2021) grip ratios."""
import numpy as np
import sim

# which (shoulder ratio, elbow ratio) pair gets closest to Larsen et al. 2021: narrow/medium 0.952, wide/medium 1.008
d = sim.DEFAULT.copy()


def act(g):
    """Textbook technique with grip g."""
    a = d.copy()
    a[2] = g
    return a


best = []
for add in np.arange(0.4, 3.01, 0.05):
    sim.ADD_RATIO = add
    for er in np.arange(0.2, 3.01, 0.02):
        f = [sim.static_force(act(g), 1, er)[2].min() for g in (1.0, 1.4, 1.7)]
        n, w = f[0] / f[1], f[2] / f[1]
        best.append((abs(n - 0.952) + abs(w - 1.008), add, er, n, w))
best.sort()
print('error, shoulder ratio, elbow ratio, narrow/medium, wide/medium')
for b in best[:8]:
    print(np.round(b, 3))
