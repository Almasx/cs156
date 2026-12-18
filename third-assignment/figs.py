"""All figures for the paper (run after tune.py, weights.py, sweep.py, seq_rl.py)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import rl
import sim


def box(ax, x, y, text, w=0.2, h=0.13):
    """Draw a labeled rectangle centered at (x, y)."""
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fill=False, lw=1.5))
    ax.text(x, y, text, ha='center', va='center', fontsize=9)


def arrow(ax, a, b):
    """Draw an arrow from point a to point b."""
    ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='->', lw=1.5))


with plt.xkcd(scale=0.6, length=80, randomness=2):
    plt.rcParams['font.family'] = 'Comic Neue'
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    box(ax, 0.1, 0.8, 'my gym log\n562 bench sets')
    box(ax, 0.1, 0.45, 'InertiaX\nbar speed data')
    box(ax, 0.1, 0.12, 'grip width\nstudies')
    box(ax, 0.36, 0.8, 'lifter model\nstrength, reps,\nfatigue')
    box(ax, 0.62, 0.45, '2D bench\nsimulator')
    box(ax, 0.88, 0.45, 'optimizers\nCEM, REINFORCE,\nsearch, surrogate')
    box(ax, 0.62, 0.8, 'rep prediction\nvs class models')
    box(ax, 0.88, 0.12, 'technique\nleaderboard')
    arrow(ax, (0.2, 0.8), (0.26, 0.8))
    arrow(ax, (0.46, 0.8), (0.52, 0.8))
    arrow(ax, (0.4, 0.73), (0.55, 0.52))
    arrow(ax, (0.2, 0.45), (0.52, 0.45))
    arrow(ax, (0.2, 0.14), (0.53, 0.4))
    arrow(ax, (0.72, 0.47), (0.78, 0.47))
    arrow(ax, (0.78, 0.42), (0.72, 0.42))
    arrow(ax, (0.88, 0.38), (0.88, 0.19))
    ax.text(0.75, 0.52, 'action', fontsize=8); ax.text(0.74, 0.36, 'reward', fontsize=8)
    plt.savefig('figs/pipeline_diagram.png', dpi=130)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    box(ax, 0.12, 0.5, 'policy\nN(mu, sigma)', 0.18)
    box(ax, 0.37, 0.8, 'sample a batch\nof techniques', 0.2)
    box(ax, 0.63, 0.8, 'simulate each set\nwith random\nreadiness', 0.2, 0.17)
    box(ax, 0.88, 0.5, 'rewards\nR1 ... RB', 0.17)
    box(ax, 0.63, 0.2, 'advantage\n(R - mean) / sd', 0.2)
    box(ax, 0.37, 0.2, 'gradient step\non mu, log sigma\n(Adam)', 0.2, 0.17)
    arrow(ax, (0.2, 0.58), (0.27, 0.75)); arrow(ax, (0.47, 0.8), (0.53, 0.8)); arrow(ax, (0.73, 0.75), (0.82, 0.58))
    arrow(ax, (0.82, 0.42), (0.73, 0.25)); arrow(ax, (0.53, 0.2), (0.47, 0.2)); arrow(ax, (0.27, 0.25), (0.2, 0.42))
    ax.text(0.42, 0.5, 'one REINFORCE iteration\n(CEM: keep the best,\nrefit mu and sigma)', ha='center', fontsize=9)
    plt.savefig('figs/rl_iteration.png', dpi=130)
    plt.close()
plt.rcParams.update(plt.rcParamsDefault)

a = sim.DEFAULT
x, y, dz = sim.path(a)
d_sh, d_el, elbow = sim.moment_arms(x, y, dz)
plt.figure(figsize=(6, 5))
plt.plot(x, y, 'k--', label='bar path')
plt.plot([0, elbow[0, 0], x[0]], [0, elbow[0, 1], y[0]], 'o-', label='arm at chest touch')
plt.plot([0, elbow[-1, 0], x[-1]], [0, elbow[-1, 1], y[-1]], 'o-', alpha=0.5, label='arm at lockout')
plt.annotate('', xy=(x[0], y[0] + 0.01), xytext=(x[0], y[0] + 0.12), arrowprops=dict(arrowstyle='->', color='r'))
plt.text(x[0] - 0.25, y[0] + 0.13, 'bar weight mg', color='r')
plt.plot([0, x[0]], [y[0] - 0.03, y[0] - 0.03], 'r', lw=3)
plt.text(0.01, y[0] - 0.04, 'shoulder arm |x|', color='r', fontsize=8)
plt.plot([elbow[0, 0], x[0]], [-0.06, -0.06], 'm', lw=3)
plt.text(elbow[0, 0], -0.1, 'elbow arm (x part)', color='m', fontsize=8)
plt.text(0.01, 0.01, 'shoulder joint', fontsize=8)
plt.xlim(-0.35, 0.25); plt.ylim(-0.15, 0.75)
plt.gca().set_aspect('equal')
plt.xlabel('x (m), minus = toward belly'); plt.ylabel('height above shoulder (m)')
plt.legend(fontsize=7, loc='upper left'); plt.title('side view')
plt.savefig('figs/moment_arms.png'); plt.close()

plt.figure(figsize=(7, 4))
for g, c in [(1.0, 'C0'), (1.6, 'C1'), (2.1, 'C2')]:
    aa = sim.DEFAULT.copy(); aa[2] = g
    xx, yy, dzz = sim.path(aa)
    _, _, el = sim.moment_arms(xx, yy, dzz)
    for side in [1, -1]:
        sx = side * sim.SHW / 2
        plt.plot([sx, sx + side * el[0, 2], sx + side * dzz], [0, el[0, 1], yy[0]], 'o-', color=c, label=f'grip {g}x' if side == 1 else None)
aa = sim.DEFAULT.copy(); aa[2] = 2.1
xx, yy, dzz = sim.path(aa)
plt.plot([sim.SHW / 2, sim.SHW / 2 + dzz], [yy[0] + 0.05, yy[0] + 0.05], 'r', lw=3)
plt.text(sim.SHW / 2, yy[0] + 0.08, 'frontal shoulder arm dz (2.1x)', color='r', fontsize=8)
plt.scatter([-sim.SHW / 2, sim.SHW / 2], [0, 0], c='k', zorder=5)
plt.text(-0.12, -0.06, 'shoulder joints', fontsize=8)
plt.gca().set_aspect('equal'); plt.ylim(-0.15, 0.5)
plt.xlabel('left right (m)'); plt.ylabel('height above shoulder (m)')
plt.legend(fontsize=7); plt.title('front view at chest touch')
plt.savefig('figs/front_view_grip.png'); plt.close()

sw = pd.read_csv('results/sweep.csv')
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for (cg, root), g in sw.groupby(['close_target', 'root']):
    if cg == 0.952 and root == 'low':
        continue
    lab = f'{root} elbow ratio, close grip target {cg}'
    ax[0].plot(g.add_ratio, g.grip, 'o-', label=lab)
    ax[1].plot(g.add_ratio, g.learned_1rm, 'o-', label=lab)
ax[1].axhspan(274.2 * 0.9, 274.2 * 1.1, color='g', alpha=0.15)
ax[1].axhline(274.2, color='k', lw=1)
ax[0].set_ylabel('learned grip (x shoulder width)')
ax[1].set_ylabel('simulated 1RM of learned technique (lb)')
for a_ in ax:
    a_.set_xlabel('frontal / side shoulder strength ratio')
ax[0].legend(fontsize=7)
plt.savefig('figs/sensitivity.png'); plt.close()

c = pd.read_csv('results/rl_curves.csv')
plt.figure()
for m, g in c[~c.method.str.contains('2048')].groupby('method'):
    s = g.groupby('calls').exp_reward
    plt.plot(s.mean().index, s.mean().values, label=m)
plt.xlabel('simulator calls'); plt.ylabel('expected reward'); plt.title('mean of 5 seeds')
plt.legend(fontsize=7)
plt.savefig('figs/learning_curves.png'); plt.close()
plt.figure()
for m, g in c[c.method.str.contains('2048')].groupby('method'):
    s = g.groupby('calls').exp_reward
    plt.plot(s.mean().index, s.mean().values, label=m.replace(' 2048', ''))
    plt.fill_between(s.mean().index, s.min().values, s.max().values, alpha=0.2)
plt.axvline(512, color='k', ls=':')
plt.xlabel('simulator calls'); plt.ylabel('expected reward'); plt.legend()
plt.savefig('figs/learning_curves_long.png'); plt.close()

fin = pd.read_csv('results/rl_final.csv')
learned = fin[fin.method == 'CEM untuned'][sim.NAMES].mean().values
techs = dict(sim.TECHNIQUES)
techs['CEM (seed mean)'] = learned
techs['REINFORCE tuned (seed mean)'] = fin[fin.method == 'REINFORCE tuned'][sim.NAMES].mean().values
rows = []
for n, aa in techs.items():
    e = rl.expected((aa - sim.LOW) / (sim.HIGH - sim.LOW), full=True)
    rows.append(dict(technique=n, **e))
lb = pd.DataFrame(rows).sort_values('reward')
lb.to_csv('results/leaderboard.csv', index=False)
print(lb[['technique', 'reward', 'r_power', 'r_reps', 'r_stress', 'reps', 'mean_power', 'one_rm_lb', 'stress']].round(3).to_string(index=False))
plt.figure(figsize=(7, 4))
plt.barh(lb.technique, lb.reward)
plt.xlabel('expected reward (simulated)'); plt.title('technique leaderboard, 215 lb')
plt.subplots_adjust(left=0.35)
plt.savefig('figs/leaderboard.png'); plt.close()

two = lb[lb.technique.isin(['textbook', 'CEM (seed mean)'])].set_index('technique')
plt.figure(figsize=(6, 4))
xs = np.arange(3)
plt.bar(xs - 0.2, two.loc['textbook', ['r_power', 'r_reps', 'r_stress']], 0.4, label='textbook')
plt.bar(xs + 0.2, two.loc['CEM (seed mean)', ['r_power', 'r_reps', 'r_stress']], 0.4, label='CEM technique')
plt.xticks(xs, ['power term', 'reps term', 'stress term'])
plt.axhline(0, color='k', lw=1); plt.legend(); plt.ylabel('reward contribution')
plt.savefig('figs/reward_parts.png'); plt.close()

plt.figure(figsize=(5, 5))
for n, aa in techs.items():
    xx, yy, _ = sim.path(aa)
    plt.plot(xx, yy, label=n, lw=3 if 'seed' in n else 1)
plt.xlabel('x (m), minus = toward belly'); plt.ylabel('bar height above shoulder (m)')
plt.legend(fontsize=7); plt.title('bar paths, simulated')
plt.savefig('figs/bar_paths.png'); plt.close()

w = pd.read_csv('results/weights.csv')
ws = w.groupby('w', sort=False)[['reps', 'textbook_reps', 'one_rm', 'grip_ratio', 'touch_x', 'ecc_s']].mean()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
xs = np.arange(len(ws))
ax[0].bar(xs - 0.2, ws.textbook_reps, 0.4, label='textbook'); ax[0].bar(xs + 0.2, ws.reps, 0.4, label='CEM technique')
ax[0].set_ylabel('reps at 215 lb'); ax[0].legend()
ax[1].bar(xs, ws.one_rm); ax[1].axhline(274.2, color='k'); ax[1].set_ylabel('simulated 1RM of CEM technique (lb)')
for a_ in ax:
    a_.set_xticks(xs); a_.set_xticklabels([s.replace(' ', '') for s in ws.index], rotation=30, fontsize=7)
    a_.set_xlabel('weights (power, reps, stress)')
plt.savefig('figs/weights.png'); plt.close()

sc = pd.read_csv('results/seq_curves.csv')
sp = pd.read_csv('results/seq_policy_reps.csv')
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
fin_s = sc[sc.sets == sc.sets.max()].groupby('method').ret.agg(['mean', 'std'])
names = ['textbook tempo'] + list(fin_s.index)
import re
tb = float(re.search(r'textbook tempo .* expected return ([0-9.]+)', open('logs/seq_rl.txt').read()).group(1))
vals = [tb] + list(fin_s['mean'])
errs = [0] + list(fin_s['std'])
ax[0].bar(names, vals, yerr=errs)
ax[0].set_ylim(0, 0.4); ax[0].set_ylabel('expected return after 512 sets')
ax[0].tick_params(axis='x', labelsize=7)
pm = sp.groupby('rep')[['ecc_s', 'conc_vmax']].mean()
ax[1].plot(pm.index, pm.ecc_s, 'o-', label='eccentric time (s)')
ax[1].plot(pm.index, pm.conc_vmax, 's-', label='concentric speed cap (m/s)')
ax[1].set_ylim(0, 3); ax[1].set_xlabel('rep'); ax[1].legend(fontsize=8); ax[1].set_title('sequential policy, average day')
plt.savefig('figs/sequential.png'); plt.close()

env = sim.Bench()
traj = []
for n, aa in [('textbook', sim.DEFAULT), ('CEM', learned)]:
    xx, yy, f, d = sim.static_force(aa, env.tau_sh)
    ok, t, _, vs = sim.one_rep(yy, f, 1.0, aa[4], env.mass)
    ts = np.concatenate([[0], np.cumsum(np.diff(yy) / np.maximum((vs[1:] + vs[:-1]) / 2, 1e-3))]) if ok else None
    traj.append((n, xx, yy, ts))
T = max(tr[3][-1] for tr in traj if tr[3] is not None)
fig, ax = plt.subplots(figsize=(4, 4))
dots = [ax.plot([], [], 'o', ms=12, label=n)[0] for n, *_ in traj]
for n, xx, yy, ts in traj:
    ax.plot(xx, yy, ':', color='gray')
ax.set_xlim(-0.17, 0.03); ax.set_ylim(0.25, 0.7); ax.legend(fontsize=7)
frames = np.linspace(0, T, 40)


def upd(k):
    """Animation frame. Move each dot to its bar position at time frames[k]."""
    for dot, (n, xx, yy, ts) in zip(dots, traj):
        if ts is not None:
            i = min(np.searchsorted(ts, frames[k]), len(xx) - 1)
            dot.set_data([xx[i]], [yy[i]])
    return dots


FuncAnimation(fig, upd, frames=len(frames)).save('figs/bar_path.gif', writer=PillowWriter(fps=12))
plt.close()
print('figs done')
