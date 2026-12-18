"""Check what drives the bounce technique 1RM. Uses one change at a time on the textbook technique, full readiness."""
import sim

env = sim.Bench()


def orm(a):
    """1RM in lb of a technique at readiness 1."""
    return env.run(a, readiness=1.0)['one_rm_lb']


base = sim.DEFAULT.copy()
touch = base.copy(); touch[0] = -0.06
ecc = base.copy(); ecc[3] = 0.4
print('1RM check, full readiness')
print('textbook (touch -0.08, lowering 2.0 s) %.1f lb' % orm(base))
print('textbook with touch -0.06 only %.1f lb' % orm(touch))
print('textbook with lowering 0.4 s only %.1f lb' % orm(ecc))
print('bounce bro (touch -0.06, lowering 0.4 s) %.1f lb' % orm(sim.TECHNIQUES['bounce bro']))
