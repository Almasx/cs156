"""Calibrate CHEST, V0, HILL_K (and optionally ELBOW_RATIO) against InertiaX and my close grip ratio."""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import sim

BINS = [(0.3, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.1)]


def public_bench():
    """InertiaX bench rows with a positive load and estimated 1RM."""
    pub = pd.read_csv('public/inertiax/reps.csv').merge(pd.read_csv('public/inertiax/sessions.csv'), on='session_id')
    bp = pub[(pub.exercise == 'Press Banca') & (pub.load_kg > 0) & (pub.estimated_1rm_kg > 0)].copy()
    bp['p'] = bp.load_kg / bp.athlete_id.map(bp.groupby('athlete_id').estimated_1rm_kg.median())
    return bp[(bp.p > 0.3) & (bp.p < 1.1) & bp.rom_cm.between(15, 80)]


def calibrate(add_ratio=2.0, elbow_ratio=3.0, close_target=None, verbose=True, er_range=(0.2, 3.0)):
    """Sets sim globals. elbow_ratio=None fits it to close_target (close grip / default static strength)."""
    sim.ADD_RATIO = add_ratio
    bp = public_bench()
    first = bp[bp.rep_number == 1]
    out = dict(add_ratio=add_ratio)
    x, y, dz = sim.path(sim.DEFAULT)
    sim.CHEST = float(y[-1] - bp.rom_cm.median() / 100)
    out['CHEST'] = sim.CHEST
    if elbow_ratio is None:
        close = sim.TECHNIQUES['close grip']
        grid = np.arange(er_range[0], er_range[1] + 1e-9, 0.02)
        r = [sim.static_force(close, 1, er)[2].min() / sim.static_force(sim.DEFAULT, 1, er)[2].min() for er in grid]
        i = int(np.argmin(np.abs(np.array(r) - close_target)))
        elbow_ratio, out['close_ratio_reached'] = float(grid[i]), float(r[i])
    sim.ELBOW_RATIO = elbow_ratio
    out['ELBOW_RATIO'] = elbow_ratio
    med = [first[(first.p > lo) & (first.p <= hi)].mean_velocity_ms.median() for lo, hi in BINS]
    e1 = sim.P['e1rm_end'][0] * sim.LB
    _, yy, f1, _ = sim.static_force(sim.DEFAULT, 1.0)
    best = None
    for v0 in np.arange(1.0, 6.01, 0.1):
        for k in [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0]:
            tau = sim.min_cap(yy, f1, 9.0, e1, v0, k)
            mv = []
            for lo, hi in BINS:
                ok, t, _, _ = sim.one_rep(yy, f1, tau, 9.0, min((lo + hi) / 2, 0.97) * e1, v0, k)
                mv.append((yy[-1] - yy[0]) / t if ok else 0)
            err = np.sqrt(np.mean((np.array(mv) - med) ** 2))
            if best is None or err < best[0]:
                best = (err, v0, k, mv)
    sim.V0, sim.HILL_K = float(best[1]), float(best[2])
    out.update(V0=sim.V0, HILL_K=sim.HILL_K, rmse=float(best[0]), public_first_rep_median=med, sim_first_rep=best[3])
    if verbose:
        print(f'CHEST {sim.CHEST:.3f} m, ELBOW_RATIO {elbow_ratio}, ADD_RATIO {add_ratio}, V0 {sim.V0:.1f}, HILL_K {sim.HILL_K}, '
              f'rmse vs first rep medians (6 bins) {best[0]:.3f} m/s')
        for (lo, hi), a, b in zip(BINS, med, best[3]):
            print(f'  p {lo} to {hi}: public first rep median {a:.3f}, sim {b:.3f}')
    return out


if __name__ == '__main__':
    bp = public_bench()
    rho = spearmanr(bp.p, bp.mean_velocity_ms)
    print(f'bench reps kept {len(bp)}, first reps {(bp.rep_number == 1).sum()}, athletes {bp.athlete_id.nunique()}')
    print(f'Spearman p vs mean velocity {rho.statistic:.3f} (p is load / the dataset velocity based 1RM)')
    out = calibrate()
    print('grid edges: V0 1.0 to 6.0, HILL_K 0.1 to 5.0')
    json.dump(out, open(sim.CALIB, 'w'), indent=1)
