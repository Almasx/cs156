"""Lifter model from the bench log: e1RM curve over time and the reps / fatigue curve, with session bootstraps."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(156)
B = 1000

bench = pd.read_csv('results/bench_sets.csv', parse_dates=['date'])
allb = pd.read_csv('results/bench_flat_with_variants.csv', parse_dates=['date'])
allb = allb[allb.variant == 'plain']

# strength over time: best Epley e1RM per session, normal sets with <= 12 reps
s = allb[(allb.is_drop == 0) & (allb.reps <= 12)].copy()
s['e1'] = s.weight_lb * (1 + s.reps / 30)
sess = s.groupby('session_id').agg(date=('date', 'first'), e1=('e1', 'max')).reset_index().sort_values('date')
t0 = sess.date.min()
sess['t'] = (sess.date - t0).dt.days / 365.25
print('sessions used for strength curve', len(sess))

def fit_curve(t, y):
    """Cubic spline (6 knots, ridge) of log session maximum e1RM against time in years."""
    m = make_pipeline(SplineTransformer(n_knots=6, degree=3), Ridge(alpha=1.0))
    m.fit(t.reshape(-1, 1), np.log(y))
    return m

tt = np.linspace(0, sess.t.max(), 200)
m = fit_curve(sess.t.values, sess.e1.values)
fit = np.exp(m.predict(tt.reshape(-1, 1)))
resid = np.log(sess.e1.values) - m.predict(sess.t.values.reshape(-1, 1))
readiness_sd = resid.std(ddof=1)
boots = []
for b in range(B):
    i = rng.integers(0, len(sess), len(sess))
    mb = fit_curve(sess.t.values[i], sess.e1.values[i])
    boots.append(np.exp(mb.predict(tt.reshape(-1, 1))))
boots = np.array(boots)
lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)

out = {}
for name, idx in [('start', 0), ('end', -1)]:
    out['e1rm_' + name] = [float(fit[idx]), float(lo[idx]), float(hi[idx])]
    print(f'e1RM curve at {name} ({(t0 + pd.Timedelta(days=tt[idx]*365.25)).date()}): {fit[idx]:.1f} lb [{lo[idx]:.1f}, {hi[idx]:.1f}]')
out['readiness_sd_log'] = float(readiness_sd)
print(f'session to session sd of log e1RM around the curve: {readiness_sd:.4f}')

plt.scatter(sess.date, sess.e1, s=8, alpha=0.5)
dd = t0 + pd.to_timedelta(tt * 365.25, unit='D')
plt.plot(dd, fit, 'k')
plt.fill_between(dd, lo, hi, alpha=0.3)
plt.ylabel('e1RM (lb)')
plt.title('bench e1RM per session')
plt.savefig('figs/strength_curve.png')
plt.close()

# reps to failure + fatigue: r = a * (1/p_eff - 1)^b, p_eff = w / (E * exp(-phi * prev_rel_vol))
dev = bench[bench.split == 'dev']

def predict(theta, df):
    """Reps from relative intensity with fatigue from earlier bench sets that session."""
    a, b, phi = theta
    E = df.last3_e1.values * np.exp(-phi * df.prev_rel_vol.values)
    x = np.maximum(E / df.weight_lb.values - 1, 1e-3)
    return np.clip(a * x ** b, 1, 30)

def fit_params(df):
    """Soft L1 least squares for (a, b, phi) on the dev sets."""
    res = least_squares(lambda th: predict(th, df) - df.reps.values, x0=[30, 1, 0.05],
                        bounds=([1, 0.2, 0], [100, 3, 1]), loss='soft_l1')
    return res.x

theta = fit_params(dev)
print('lifter params a, b, phi on dev:', np.round(theta, 4))
sessions = dev.session_id.unique()
groups = {k: g for k, g in dev.groupby('session_id')}
bt = []
for b in range(B):
    pick = rng.choice(sessions, len(sessions))
    bt.append(fit_params(pd.concat([groups[k] for k in pick])))
bt = np.array(bt)
ci = np.percentile(bt, [2.5, 97.5], axis=0)
for n, v, l, h in zip(['a', 'b', 'phi'], theta, ci[0], ci[1]):
    print(f'{n} = {v:.4f} [{l:.4f}, {h:.4f}]')
    out[n] = [float(v), float(l), float(h)]
print('dev MAE of lifter model (in sample):', round(np.abs(predict(theta, dev) - dev.reps).mean(), 3))

p = np.linspace(0.5, 0.97, 100)
for th in bt[:200]:
    plt.plot(p, th[0] * (1 / p - 1) ** th[1], color='C0', alpha=0.03)
plt.plot(p, theta[0] * (1 / p - 1) ** theta[1], 'k', label='fit')
plt.plot(p, 30 * (1 / p - 1), 'r--', label='Epley')
fresh = dev[dev.prev_rel_vol == 0]
plt.scatter(fresh.weight_lb / fresh.last3_e1, fresh.reps, s=8, alpha=0.4, label='first bench set of session')
plt.xlabel('weight / e1RM')
plt.ylabel('reps')
plt.ylim(0, 25)
plt.legend()
plt.savefig('figs/reps_curve.png')
plt.close()

json.dump(out, open('results/lifter_params.json', 'w'), indent=1)
