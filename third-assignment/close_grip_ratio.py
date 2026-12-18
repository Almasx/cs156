"""Compute the close grip to plain estimated 1RM ratio and session bootstrap interval from the workout log."""
import numpy as np
import pandas as pd

f = pd.read_csv('results/bench_flat_with_variants.csv', parse_dates=['date'])
cg = f[(f.variant == 'close_grip') & (f.is_drop == 0) & (f.reps <= 12)].copy()
cg['e1'] = cg.weight_lb * (1 + cg.reps / 30)
s = cg.groupby('session_id').agg(date=('date', 'first'), e1=('e1', 'max')).reset_index()
p = f[(f.variant == 'plain') & (f.is_drop == 0) & (f.reps <= 12)].copy()
p['e1'] = p.weight_lb * (1 + p.reps / 30)
ps = p.groupby('session_id').agg(date=('date', 'first'), e1=('e1', 'max'))
rat = []
for _, r in s.iterrows():
    prev = ps[(ps.date <= r.date) & (ps.date > r.date - pd.Timedelta(days=42))]
    if len(prev):
        rat.append(r.e1 / prev.e1.max())
rat = np.array(rat)
print('close grip sessions', len(s), 'with plain bench within 6 weeks', len(rat))
print('ratio median', np.median(rat).round(3), 'IQR', np.percentile(rat, [25, 75]).round(3))
rng = np.random.default_rng(156)
b = [np.median(rng.choice(rat, len(rat))) for _ in range(2000)]
print('boot CI', np.percentile(b, [2.5, 97.5]).round(3))
