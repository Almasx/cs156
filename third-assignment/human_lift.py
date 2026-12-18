"""Animated human lifter on a bench, textbook rep next to the CEM technique, driven by sim.py.

Segment lengths use Winter (2009) ratios of stature H. Bar path, elbow positions and moment arms come from
sim.path and sim.moment_arms, the press phase from sim.one_rep, the lowering phase is a minimum jerk profile
over the technique's lowering time. Joint torques are (m (g + a) / 2) times the horizontal moment arm.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from matplotlib.patches import Polygon, Circle, Ellipse, Rectangle
from scipy.interpolate import splprep, splev
import sim

H = sim.H
FPS = 25
BENCH_TOP, FLOOR = -0.09, -0.52
LOAD_KG = 215 * sim.LB
SKIN, SHIRT, SHORTS = '#e3b896', '#34506b', '#3d3d3d'


def capsule(p0, p1, r0, r1=None, n=14):
    """Polygon around the segment p0 to p1 with round ends of radius r0 and r1."""
    r1 = r0 if r1 is None else r1
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ang = np.arctan2(*(p1 - p0)[::-1])
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    a = np.c_[p1[0] + r1 * np.cos(ang + t), p1[1] + r1 * np.sin(ang + t)]
    b = np.c_[p0[0] + r0 * np.cos(ang + np.pi + t), p0[1] + r0 * np.sin(ang + np.pi + t)]
    return np.vstack([a, b])


def two_link(a, b, l1, l2, up=True):
    """Middle joint of a two link chain from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.linalg.norm(b - a)
    x = (l1 ** 2 - l2 ** 2 + d ** 2) / (2 * d)
    h = np.sqrt(max(l1 ** 2 - x ** 2, 0))
    u = (b - a) / d
    n = np.array([-u[1], u[0]])
    c1, c2 = a + x * u + h * n, a + x * u - h * n
    return c1 if (c1[1] > c2[1]) == up else c2


def kinematics(act, env):
    """Time series for one rep: lowering then press, then hold at lockout."""
    x, y, dz = sim.path(act)
    d_sh, d_el, elbow = sim.moment_arms(x, y, dz)
    _, _, f, _ = sim.static_force(act, env.tau_sh)
    ok, tc, work, vs = sim.one_rep(y, f, 1.0, act[4], env.mass)
    n = len(y)
    s_grid = np.linspace(0, 1, n)
    rom = y[-1] - y[0]
    dy = np.diff(y)
    tg = np.concatenate([[0], np.cumsum(dy / np.maximum((vs[1:] + vs[:-1]) / 2, 1e-3))])
    te = act[3]
    dt = 1 / FPS
    total = te + tc
    T = total + 0.6
    t = np.arange(0, T + 1e-9, dt)
    s = np.ones_like(t)
    v = np.zeros_like(t)
    for i, ti in enumerate(t):
        if ti < te:
            u = ti / te
            s[i] = 1 - (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
        elif ti < total:
            s[i] = np.interp(ti - te, tg, s_grid)
    v = np.gradient(s * rom, t)
    conc = (t >= te) & (t < total)
    v[conc] = np.interp(t[conc] - te, tg, vs)
    a = np.gradient(v, t)
    a[t >= total] = 0
    force = LOAD_KG * (sim.G + a)
    out = dict(t=t, s=s, v=v, a=a, power=force * v, rom=rom, x=x, y=y, d_sh=d_sh, d_el=d_el, elbow=elbow, dz=dz,
               te=te, tc=tc, total=total)
    out['x_t'] = np.interp(s, s_grid, x)
    out['y_t'] = np.interp(s, s_grid, y)
    out['ex'] = np.interp(s, s_grid, elbow[:, 0])
    out['ey'] = np.interp(s, s_grid, elbow[:, 1])
    out['ez'] = np.interp(s, s_grid, elbow[:, 2])
    out['sh_tq'] = force / 2 * np.interp(s, s_grid, d_sh)
    out['el_tq'] = force / 2 * np.interp(s, s_grid, d_el)
    out['height'] = out['y_t'] - y[0]
    return out


def setup_panel(ax, title, sub):
    """Draw the fixed scene: floor, bench, rack, legs, torso and head."""
    ax.set_xlim(-1.4, 0.7); ax.set_ylim(-0.6, 1.05); ax.set_aspect('equal'); ax.axis('off')
    ax.add_patch(Rectangle((-1.4, FLOOR - 0.03), 2.1, 0.03, color='#bbbbbb', zorder=0))
    for bx in (-0.62, 0.38):
        ax.add_patch(Rectangle((bx - 0.03, FLOOR), 0.06, BENCH_TOP - FLOOR - 0.06, color='#555555', zorder=1))
    ax.add_patch(Rectangle((-0.75, BENCH_TOP - 0.06), 1.25, 0.06, color='#222222', zorder=2))
    ax.add_patch(Rectangle((0.52, FLOOR), 0.05, 1.3, color='#777777', zorder=0))
    sh = np.array([0.0, 0.0])
    hip = np.array([-0.288 * H, 0.01])
    ankle = np.array([hip[0] - 0.49, FLOOR + 0.039 * H])
    thigh, shank = 0.245 * H, 0.246 * H
    knee = two_link(hip, ankle, thigh, shank, up=True)
    ax.add_patch(Polygon(capsule(ankle, ankle + [-0.22, -0.035], 0.04, 0.03), color='#f2f2f2', ec='k', lw=0.8, zorder=2))
    ax.add_patch(Polygon(capsule(ankle, knee, 0.045, 0.055), color=SKIN, ec='#7a5c45', lw=0.8, zorder=2))
    ax.add_patch(Polygon(capsule(hip, knee, 0.085, 0.06), color=SHORTS, ec='k', lw=0.8, zorder=3))
    pts = np.array([[0.05, BENCH_TOP], [-0.12, BENCH_TOP + 0.015], [-0.30, BENCH_TOP + 0.075], [-0.48, BENCH_TOP],
                    [-0.60, BENCH_TOP + 0.02], [-0.58, 0.14], [-0.40, 0.22], [-0.25, 0.27],
                    [-0.08, sim.CHEST - 0.015], [0.04, 0.25], [0.13, 0.10], [0.12, BENCH_TOP + 0.04]])
    tck, _ = splprep(np.vstack([pts, pts[:1]]).T, s=0, per=True)
    sx, sy = splev(np.linspace(0, 1, 200), tck)
    ax.add_patch(Polygon(np.c_[sx, sy], color=SHIRT, ec='k', lw=0.8, zorder=3))
    ax.add_patch(Polygon(capsule([0.13, 0.03], [0.24, 0.0], 0.05), color=SKIN, ec='#7a5c45', lw=0.8, zorder=3))
    ax.add_patch(Ellipse((0.36, 0.0 + 0.01), 0.27, 0.215, color=SKIN, ec='#7a5c45', lw=0.8, zorder=3))
    ax.add_patch(Circle((0.41, 0.04), 0.012, color='k', zorder=4))
    ax.set_title(title, fontsize=12, loc='left', y=0.96)
    ax.text(-1.38, 0.96, sub, fontsize=8, va='top', color='#333333')


class Panel:
    """Moving parts and readouts for one technique."""

    def __init__(self, ax, kin, title, sub, norm, cmap):
        """Set up patches, readouts and front view inset for one panel."""
        self.ax, self.k, self.norm, self.cmap = ax, kin, norm, cmap
        setup_panel(ax, title, sub)
        self.up = Polygon(np.zeros((4, 2)), color=SKIN, ec='#7a5c45', lw=1, zorder=6)
        self.fa = Polygon(np.zeros((4, 2)), color=SKIN, ec='#7a5c45', lw=1, zorder=6)
        for p in (self.up, self.fa):
            ax.add_patch(p)
        self.halo = [Circle((0, 0), 0.085, alpha=0.35, zorder=7, lw=0) for _ in range(2)]
        self.joint = [Circle((0, 0), 0.052, ec='k', lw=1.2, zorder=8) for _ in range(2)]
        for c in self.halo + self.joint:
            ax.add_patch(c)
        self.plate = [Circle((0, 0), r, fill=False, ec=col, lw=2, zorder=5, alpha=0.8)
                      for r, col in [(0.225, '#b03030'), (0.20, '#2c5aa0'), (0.10, '#444444')]]
        self.disc = Circle((0, 0), 0.225, color='#b03030', alpha=0.12, zorder=5, lw=0)
        self.bar = Circle((0, 0), 0.018, color='#222222', zorder=9)
        for c in self.plate + [self.disc, self.bar]:
            ax.add_patch(c)
        self.txt = ax.text(-1.38, 0.80, '', fontsize=9, family='monospace', va='top', zorder=10)
        self.clock = ax.text(0.68, 0.96, '', fontsize=9, ha='right', va='top', color='#333333')
        self.fax = ax.inset_axes([0.67, 0.56, 0.31, 0.34])
        fa = self.fax
        fa.set_xlim(-0.65, 0.65); fa.set_ylim(-0.12, 0.85); fa.set_aspect('equal'); fa.axis('off')
        fa.set_title('front view', fontsize=7, y=0.93)
        self.fl = [fa.plot([], [], '-', color='#7a5c45', lw=5, solid_capstyle='round')[0] for _ in range(2)]
        self.fbar = fa.plot([], [], '-', color='#222222', lw=2)[0]
        self.fj = [fa.scatter([], [], s=40, zorder=5, ec='k') for _ in range(4)]

    def update(self, i):
        """Move arm, bar, joints and text readouts to frame i."""
        k = self.k
        i = min(i, len(k['t']) - 1)
        hand = np.array([k['x_t'][i], k['y_t'][i]])
        elb = np.array([k['ex'][i], k['ey'][i]])
        self.up.set_xy(capsule([0, 0], elb, 0.055, 0.045))
        self.fa.set_xy(capsule(elb, hand, 0.043, 0.036))
        for c, p, q in zip(self.joint, [[0, 0], elb], [k['sh_tq'][i], k['el_tq'][i]]):
            c.center = p
            c.set_facecolor(self.cmap(self.norm(q)))
        for c, p, q in zip(self.halo, [[0, 0], elb], [k['sh_tq'][i], k['el_tq'][i]]):
            c.center = p
            c.set_facecolor(self.cmap(self.norm(q)))
        for c in self.plate + [self.disc, self.bar]:
            c.center = hand
        self.txt.set_text('bar height above chest %5.2f m\nbar speed            %+5.2f m/s\nbar power            %5.0f W\n'
                          'shoulder torque      %5.0f N m\nelbow torque         %5.0f N m'
                          % (k['height'][i], k['v'][i], k['power'][i], k['sh_tq'][i], k['el_tq'][i]))
        t = k['t'][i]
        phase = 'lowering' if t < k['te'] else ('press' if t < k['total'] else 'lockout')
        self.clock.set_text('t = %.2f s  %s' % (t, phase))
        dz = k['dz']
        hw = sim.SHW / 2
        for side, ln in zip([1, -1], self.fl):
            ln.set_data([side * hw, side * (hw + k['ez'][i]), side * (hw + dz)], [0, k['ey'][i], k['y_t'][i]])
        self.fbar.set_data([-hw - dz - 0.1, hw + dz + 0.1], [k['y_t'][i]] * 2)
        cols = [self.cmap(self.norm(k['sh_tq'][i])), self.cmap(self.norm(k['el_tq'][i]))] * 2
        pos = [(hw, 0), (hw + k['ez'][i], k['ey'][i]), (-hw, 0), (-hw - k['ez'][i], k['ey'][i])]
        for sc, p, c in zip(self.fj, pos, cols):
            sc.set_offsets([p]); sc.set_facecolor(c)


def build(textbook, learned, env):
    """Create the two panel figure, color scale and kinematics for textbook and learned reps."""
    ks = [kinematics(textbook, env), kinematics(learned, env)]
    n = max(len(k['t']) for k in ks)
    tmax = max(max(k['sh_tq'].max(), k['el_tq'].max()) for k in ks)
    norm = matplotlib.colors.Normalize(0, np.ceil(tmax / 10) * 10)
    cmap = plt.get_cmap('inferno')
    fig = plt.figure(figsize=(14, 6.6))
    axes = [fig.add_axes([0.01, 0.14, 0.49, 0.82]), fig.add_axes([0.5, 0.14, 0.49, 0.82])]
    subs = ['touch %.2f m, grip %.2f x shoulder width, lowering %.2f s' % (a[0], a[2], a[3]) for a in (textbook, learned)]
    panels = [Panel(axes[0], ks[0], 'textbook technique', subs[0], norm, cmap),
              Panel(axes[1], ks[1], 'RL (CEM) technique', subs[1], norm, cmap)]
    cax = fig.add_axes([0.32, 0.07, 0.36, 0.025])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
    cb.set_label('joint torque per arm (N m)', fontsize=9)
    return fig, panels, ks, n


if __name__ == '__main__':
    env = sim.Bench()
    fin = pd.read_csv('results/rl_final.csv')
    learned = fin[fin.method == 'CEM untuned'][sim.NAMES].mean().values
    fig, panels, ks, n = build(sim.DEFAULT, learned, env)
    for name, k in zip(['textbook', 'CEM'], ks):
        i = int(round(k['te'] * FPS))
        print('%s: lowering %.2f s, press %.2f s, rom %.3f m, at chest touch shoulder torque %.1f N m, elbow torque %.1f N m'
              % (name, k['te'], k['tc'], k['rom'], k['sh_tq'][i], k['el_tq'][i]))
        print('   peak shoulder torque %.1f N m, peak elbow torque %.1f N m, peak bar speed %.2f m/s, peak power %.0f W'
              % (k['sh_tq'].max(), k['el_tq'].max(), k['v'].max(), k['power'].max()))
    for p, k in zip(panels, ks):
        p.update(int(round(k['te'] * FPS)))
    fig.savefig('figs/human_touch.png', dpi=130)

    def upd(f):
        """Advance both panels to animation frame f."""
        for p in panels:
            p.update(f % n)
        return []

    FuncAnimation(fig, upd, frames=n).save('figs/human_lift.gif', writer=PillowWriter(fps=20))
    FuncAnimation(fig, upd, frames=n * 3).save('figs/human_lift.mp4', writer=FFMpegWriter(fps=FPS, bitrate=2500))
    print('saved, frames per cycle', n)
