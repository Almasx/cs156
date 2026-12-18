"""2D bench press simulator, final (literature) setting.

Inputs come from my log (strength, reps curve, readiness sd), InertiaX (ROM, force velocity),
Larsen et al. 2021 (grip ratios, via ADD_RATIO and ELBOW_RATIO) or are assumed. sim_calibrate.py
writes CHEST, V0 and HILL_K to results/sim_calib.json.
"""
import json, os
import numpy as np

H = 1.85                 # stature in m (given by the author)
LU = 0.186 * H           # upper arm, Winter segment ratios
LF = (0.146 + 0.054) * H # elbow to middle of hand
SHW = 0.38 * H / 1.78    # distance between shoulder joint centres (m). Assumed, not measured: an earlier placeholder of 0.38 m at 1.78 m stature, scaled with stature (0.395 m at 1.85 m)
LOCK_GAP = 0.005         # arm stops 5 mm short of fully straight so the elbow IK stays defined
CHEST = 0.15             # bar height at chest touch above the shoulder line, overwritten by calibration
ADD_RATIO = 2.0          # frontal plane shoulder capacity / side view capacity (tuned to Larsen et al.)
ELBOW_RATIO = 3.0        # elbow capacity / side view shoulder capacity (tuned to Larsen et al., grid edge)
V0 = 2.0                 # bar speed where force reaches zero, overwritten by calibration
HILL_K = 0.25            # force velocity curvature, overwritten by calibration
TUT_REF = 2.5            # rep duration the calibrated fatigue refers to (s), assumed
TUT_GAIN = 0.3           # extra fatigue per relative extra time under tension, assumed
G = 9.81
LB = 0.4536
NY = 120

CALIB = 'results/sim_calib.json'
if os.path.exists(CALIB):
    _c = json.load(open(CALIB))
    CHEST, V0, HILL_K = _c['CHEST'], _c['V0'], _c['HILL_K']
P = json.load(open('results/lifter_params.json'))

# action: touch x (m, minus = toward belly), J curve, grip / shoulder joint distance, eccentric s, max concentric m/s
LOW = np.array([-0.15, 0.0, 1.0, 0.4, 0.2])
HIGH = np.array([-0.05, 2.0, 2.2, 3.0, 1.5])
NAMES = ['touch_x', 'j_curve', 'grip_ratio', 'ecc_s', 'conc_vmax']


def unit_to_action(u):
    """Map u in [0, 1]^5 to a technique vector."""
    return LOW + np.clip(u, 0, 1) * (HIGH - LOW)


def path(act, n=NY):
    """Bar path x(s), y(s) and hand lateral offset dz for a technique."""
    touch, j, grip = act[0], act[1], act[2]
    dz = max(grip * SHW - SHW, 0) / 2
    top = np.sqrt((LU + LF - LOCK_GAP) ** 2 - dz ** 2)
    s = np.linspace(0, 1, n)
    y = CHEST + s * (top - CHEST)
    x = touch * (1 - s) ** (1 + j)
    return x, y, dz


def moment_arms(x, y, dz):
    """Shoulder and elbow moment arms from two link IK with a fixed elbow direction."""
    hand = np.stack([x, y, np.full_like(x, dz)], 1)
    d = np.linalg.norm(hand, axis=1)
    centre = hand * ((LU ** 2 - LF ** 2 + d ** 2) / (2 * d ** 2))[:, None]
    rc = np.sqrt(np.maximum(LU ** 2 - (centre ** 2).sum(1), 0))
    u = np.array([-0.5, -1.0, 1.0]) / 1.5
    hn = hand / d[:, None]
    e1 = u - (hn @ u)[:, None] * hn
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    elbow = centre + rc[:, None] * e1
    d_sh = np.sqrt(x ** 2 + dz ** 2)
    d_el = np.sqrt((x - elbow[:, 0]) ** 2 + (dz - elbow[:, 2]) ** 2)
    return d_sh, d_el, elbow


def static_force(act, tau_sh, elbow_ratio=None, add_ratio=None):
    """Largest static vertical bar force along the path (whichever joint limit binds)."""
    er = ELBOW_RATIO if elbow_ratio is None else elbow_ratio
    ar = ADD_RATIO if add_ratio is None else add_ratio
    x, y, dz = path(act)
    d_sh, d_el, _ = moment_arms(x, y, dz)
    f = 2 * np.minimum.reduce([tau_sh / np.maximum(np.abs(x), 1e-3), ar * tau_sh / max(dz, 1e-3) + 0 * x,
                               er * tau_sh / np.maximum(d_el, 1e-3)])
    return x, y, f, d_sh


def fv(v, v0=None, k=None):
    """Hill type force velocity factor."""
    v0 = V0 if v0 is None else v0
    k = HILL_K if k is None else k
    v = max(v, 0.0)
    return max((1 - v / v0) / (1 + v / (k * v0)), 0.0)


def reps_curve(p, a, b):
    """Reps to failure at relative load p from the lifter model, r = a (1/p - 1)^b."""
    return a * np.maximum(1 / p - 1, 1e-6) ** b


def one_rep(y, f_static, cap, vmax, mass, v0=None, k=None):
    """Integrate one concentric rep over the height grid. Returns (ok, time, work, velocities)."""
    v, t, work = 0.0, 0.0, 0.0
    vs = [0.0]
    for i in range(len(y) - 1):
        dy = y[i + 1] - y[i]
        f = cap * f_static[i] * fv(v, v0, k)
        f = min(f, mass * (G + (vmax ** 2 - v * v) / (2 * dy)))
        v2 = v * v + 2 * dy * (f / mass - G)
        if v2 <= 1e-6:
            return False, t, work, np.array(vs)
        vn = np.sqrt(v2)
        t += dy / ((v + vn) / 2)
        work += f * dy
        v = vn
        vs.append(v)
    return True, t, work, np.array(vs)


def min_cap(y, f, vmax, mass, v0=None, k=None):
    """Smallest capacity that completes one rep (bisection)."""
    lo, hi = 1e-3, 1e4
    for _ in range(28):
        mid = np.sqrt(lo * hi)
        if one_rep(y, f, mid, vmax, mass, v0, k)[0]:
            hi = mid
        else:
            lo = mid
    return hi


DEFAULT = np.array([-0.08, 1.0, 1.6, 2.0, 1.5])
TECHNIQUES = {
    'textbook': DEFAULT,
    'powerlifter wide': np.array([-0.12, 0.6, 2.1, 1.5, 1.5]),
    'close grip': np.array([-0.10, 0.8, 1.1, 2.0, 1.5]),
    'straight line': np.array([-0.08, 0.0, 1.6, 2.0, 1.5]),
    'bounce bro': np.array([-0.06, 1.0, 1.6, 0.4, 1.5]),
    'slow tempo': np.array([-0.08, 1.0, 1.6, 3.0, 0.3]),
}


class Bench:
    """One set at a fixed load. run(act) plays reps until failure and returns metrics and reward."""

    def __init__(self, e1rm_lb=None, load_lb=215.0, weights=(1.0, 1.0, 1.0), noise_sd=None):
        """Calibrate shoulder torque so the textbook technique at readiness 1 has a 1RM equal to e1rm_lb (default is the end of my strength curve)."""
        self.a, self.b = P['a'][0], P['b'][0]
        self.noise_sd = P['readiness_sd_log'] if noise_sd is None else noise_sd
        self.e1rm = (P['e1rm_end'][0] if e1rm_lb is None else e1rm_lb) * LB
        self.mass = load_lb * LB
        self.w = np.array(weights)
        self.calls = 0
        _, y, f1, _ = static_force(DEFAULT, 1.0)
        self.tau_sh = min_cap(y, f1, DEFAULT[4], self.e1rm)

    def setup(self, act, readiness):
        """Static force profile, minimum capacity to lift the load (cmin) and per rep fatigue rate lam for one technique and day."""
        x, y, f, d_sh = static_force(act, self.tau_sh)
        cmin = min_cap(y, f, act[4], self.mass)
        p = min(cmin / readiness, 0.999)
        lam = -np.log(p) / reps_curve(p, self.a, self.b)
        return y, f, d_sh, cmin, lam

    def rep(self, act, y, f, d_sh, cap, lam):
        """One rep with eccentric time act[3] and speed cap act[4]. Returns None on failure."""
        ok, t, work, vs = one_rep(y, f, cap, act[4], self.mass)
        if not ok:
            return None
        rom = y[-1] - y[0]
        cap_next = cap * np.exp(-lam * (1 + TUT_GAIN * ((act[3] + t) / TUT_REF - 1)))
        stress = (self.mass * G / 2 * d_sh).max() / self.tau_sh + 0.5 * (rom / act[3]) ** 2
        return dict(t=t, power=work / t, vel=rom / t, stress=stress, cap=cap_next)

    def run(self, act, rng=None, readiness=None):
        """Play reps until failure or 30. readiness is drawn from the log normal day to day noise if not given. Returns metrics and the three reward terms."""
        self.calls += 1
        if readiness is None:
            readiness = np.exp(rng.normal(0, self.noise_sd)) if rng is not None else 1.0
        y, f, d_sh, cmin, lam = self.setup(act, readiness)
        cap, reps, powers, vels, stress = readiness, 0, [], [], []
        while reps < 30 and cap >= cmin:
            r = self.rep(act, y, f, d_sh, cap, lam)
            if r is None:
                break
            reps += 1
            powers.append(r['power'])
            vels.append(r['vel'])
            stress.append(r['stress'])
            cap = r['cap']
        out = dict(reps=reps, rom=y[-1] - y[0], one_rm_lb=self.mass / cmin * readiness / LB,
                   mean_power=np.mean(powers) if reps else 0.0, mean_vel=np.mean(vels) if reps else 0.0,
                   first_vel=vels[0] if reps else 0.0, stress=np.mean(stress) if reps else 0.0)
        out['r_power'] = self.w[0] * out['mean_power'] / 500
        out['r_reps'] = self.w[1] * reps / 10
        out['r_stress'] = -self.w[2] * out['stress']
        out['reward'] = out['r_power'] + out['r_reps'] + out['r_stress']
        return out
