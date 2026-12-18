"""Filter flat bench press sets and variants from the cleaned workout log and save results CSVs."""
import numpy as np
import pandas as pd
import a1lib

BENCH = 'Bench Press (Barbell)'
VARIANTS = {'Bench Press - Paused (Barbell)': 'paused', 'Bench Press - Close Grip (Barbell)': 'close_grip',
            'Bench Press - Tempo (Barbell)': 'tempo'}

sets = a1lib.read_clean_sets()
feats = a1lib.build_features(sets)

flat = feats[feats.exercise.isin([BENCH] + list(VARIANTS))].copy()
flat['variant'] = flat.exercise.map(VARIANTS).fillna('plain')
for v in ['paused', 'close_grip', 'tempo']:
    flat['is_' + v] = (flat.variant == v).astype(int)
print('flat barbell bench sets incl variants', len(flat))
print(flat.variant.value_counts().to_dict())

bench = flat[flat.exercise == BENCH].copy()
print('plain barbell bench sets', len(bench), 'sessions', bench.session_id.nunique(),
      bench.date.min().date(), 'to', bench.date.max().date())
print('drop sets', bench.is_drop.sum())

# same session also had a variant? (could matter for fatigue)
var_sessions = set(flat[flat.variant != 'plain'].session_id)
bench['variant_same_session'] = bench.session_id.isin(var_sessions).astype(int)
print('bench sets in sessions that also had a variant', bench.variant_same_session.sum())

# bench only fatigue input: relative volume of earlier bench sets in the same session
bench = bench.sort_values(['sess_num', 'row_id']).reset_index(drop=True)
bench['bench_set_no'] = bench.groupby('session_id').cumcount()
rel = bench.reps * bench.weight_lb / bench.last3_e1
bench['prev_rel_vol'] = rel.groupby(bench.session_id).transform(lambda s: s.shift(1).fillna(0).cumsum())

last = sets.date.max()
print('log ends', last.date(), '; A1 holdout starts', a1lib.HOLDOUT_START.date())
print('no session after', last.date(), 'so a holdout later than the A1 window is not possible, reuse the 2026-07-05 window')
bench['split'] = np.where(bench.date >= a1lib.HOLDOUT_START, 'holdout', 'dev')
ok = bench.has_hist == 1
print('dropped for no history (first bench session):', (~ok).sum())
bench = bench[ok]
print(bench.groupby('split').agg(sets=('reps', 'size'), sessions=('session_id', 'nunique'),
                                  start=('date', 'min'), end=('date', 'max')))
bench.to_csv('results/bench_sets.csv', index=False)
flat.to_csv('results/bench_flat_with_variants.csv', index=False)
