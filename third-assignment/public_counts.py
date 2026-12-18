"""Count athletes, sessions and flat bench repetitions in the InertiaX Open VBT dataset."""
import pandas as pd

reps = pd.read_csv('public/inertiax/reps.csv')
sess = pd.read_csv('public/inertiax/sessions.csv')
ath = pd.read_csv('public/inertiax/athletes.csv')
d = reps.merge(sess, on='session_id')
print('reps rows', len(reps), 'joined', len(d), 'athletes with reps', d.athlete_id.nunique(), 'sessions with reps', d.session_id.nunique())
print('athletes.csv rows', len(ath), 'sessions.csv rows', len(sess))
b = d[d.exercise == 'Press Banca']
print('bench reps', len(b), 'athletes', b.athlete_id.nunique(), 'sessions', b.session_id.nunique())
