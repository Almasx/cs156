"""Clean editorial version of the lifter figure and animation, textbook rep next to the RL (CEM) technique.

Draws SVG and rasterizes it with headless Chrome. The body, head, legs and bench are flat light grey and
decorative. The modelled arm (shoulder, upper arm, elbow, forearm, hand) and the bar are drawn in charcoal.
Motion, bar path, elbow positions and torques come from human_lift.kinematics, which reads sim.py.
"""
import os, subprocess, shutil
import numpy as np
import pandas as pd
import sim
from human_lift import kinematics, two_link, H

FPS = 30
W, PH = 1600, 900
S = 300.0                      # pixels per metre
BENCH, FLOOR = -0.10, -0.52
INK, BODY, EDGE, MUTED, LINE = '#1F2328', '#E5E7EB', '#D1D5DB', '#6B7280', '#C9CDD3'
ACCENT, PATH, FONT = '#28A9E0', '#BFE3F5', '#28A9E0'
FONT = 'Inter'


def resample(kin, t_total):
    """Values of one rep at 30 fps over t_total seconds, holding the lockout after the rep ends."""
    t = np.arange(0, t_total + 1e-9, 1 / FPS)
    src = kin['t']
    out = {'t': t}
    for key in ['x_t', 'y_t', 'ex', 'ey', 'ez', 'sh_tq', 'el_tq', 'v', 'power', 'height']:
        out[key] = np.interp(t, src, kin[key])
    out['te'], out['tc'], out['end'] = kin['te'], kin['tc'], kin['t'][-1]
    out['rep_end'] = kin['total']
    out['dz'] = kin['dz']
    return out


BODY_PTS = [
    # sole and toe, foot pointing to the left on the floor
    (-0.99, FLOOR), (-1.06, FLOOR), (-1.085, FLOOR + 0.025), (-1.055, FLOOR + 0.065),
    (-0.985, FLOOR + 0.08), (-0.93, FLOOR + 0.095),
    # ankle and shin, calf swelling forward
    (-0.905, FLOOR + 0.16), (-0.915, FLOOR + 0.24),
    # knee, front
    (-0.93, -0.20), (-0.90, -0.125), (-0.83, -0.08),
    # thigh top, thick, rising gently to the hip
    (-0.74, -0.02), (-0.64, 0.025),
    # belly and lower chest
    (-0.53, 0.045), (-0.41, 0.08), (-0.31, 0.115),
    # chest, rounded, top just under the plate
    (-0.21, 0.133), (-0.10, 0.135), (-0.03, 0.127),
    # upper chest into the neck
    (0.05, 0.105), (0.11, 0.085), (0.16, 0.078),
    # throat and rounded chin
    (0.19, 0.074), (0.212, 0.082), (0.222, 0.10), (0.232, 0.112),
    # mouth and a soft nose
    (0.248, 0.116), (0.26, 0.121), (0.272, 0.132), (0.281, 0.14), (0.29, 0.136),
    # forehead
    (0.30, 0.132), (0.315, 0.138), (0.335, 0.144),
    # crown and back of the head, resting on the bench
    (0.365, 0.144), (0.392, 0.127), (0.408, 0.095), (0.412, 0.05),
    (0.405, 0.0), (0.385, -0.045),
    # neck into the upper back
    (0.355, -0.08), (0.315, -0.096),
    # back on the bench
    (0.25, BENCH), (-0.40, BENCH),
    # glutes and back of the thigh, leaving the bench
    (-0.60, BENCH - 0.005), (-0.69, -0.125), (-0.735, -0.175),
    # back of the knee and calf
    (-0.77, -0.25), (-0.775, -0.33), (-0.785, -0.41),
    # heel
    (-0.815, FLOOR + 0.03), (-0.855, FLOOR), (-0.92, FLOOR),
]


def smooth_closed(pts, cx, cy, tension=1.0):
    """Closed cubic spline through the points, as an SVG path."""
    P = [(cx + x * S, cy - y * S) for x, y in pts]
    n = len(P)
    d = 'M %.1f %.1f' % P[0]
    for k in range(n):
        p0, p1, p2, p3 = P[(k - 1) % n], P[k], P[(k + 1) % n], P[(k + 2) % n]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6 * tension, p1[1] + (p2[1] - p0[1]) / 6 * tension)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6 * tension, p2[1] - (p3[1] - p1[1]) / 6 * tension)
        d += ' C %.1f %.1f %.1f %.1f %.1f %.1f' % (c1 + c2 + p2)
    return d + ' Z'


def silhouette(cx, cy):
    """One continuous decorative side view silhouette, head to the right, foot on the floor."""
    pts = [(x, FLOOR if y == 'FLOOR' else y) for x, y in BODY_PTS]
    return smooth_closed(pts, cx, cy)


def text(x, y, s, size=20, fill=INK, weight=400, anchor='start', extra=''):
    """SVG text element with Inter font styling."""
    return ('<text x="%.1f" y="%.1f" font-family="%s" font-size="%s" font-weight="%s" fill="%s" '
            'text-anchor="%s" %s>%s</text>' % (x, y, FONT, size, weight, fill, anchor, extra, s))


def dim(x0, x1, y, label, cx, cy, below=False):
    """Thin horizontal dimension line with end ticks and a small label."""
    a, b = cx + min(x0, x1) * S, cx + max(x0, x1) * S
    yy = cy - y * S
    out = '<g stroke="%s" stroke-width="1.4" stroke-linecap="round">' % ACCENT
    out += '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (a, yy, b, yy)
    for xx in (a, b):
        out += '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (xx, yy - 6, xx, yy + 6)
    out += '</g>'
    if below:
        out += text((a + b) / 2, yy + 22, label, 17, ACCENT, 500, 'middle')
    elif label.startswith('shoulder'):
        out += text(b + 12, yy + 6, label, 17, ACCENT, 500, 'start')
    else:
        out += text(a - 12, yy + 6, label, 17, ACCENT, 500, 'end')
    return out


def panel(k, i, ox, title, sub, trace_upto):
    """One panel. ox is the left edge in pixels."""
    cx, cy = ox + 430, 540
    X = lambda x: cx + x * S
    Y = lambda y: cy - y * S
    o = []
    o.append(text(ox + 90, 96, title, 30, INK, 500))
    o.append(text(ox + 90, 128, sub, 18, MUTED, 400))
    # floor and bench
    o.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s" stroke-width="1.5"/>' % (ox + 60, Y(FLOOR) + 4, ox + 760, Y(FLOOR) + 4, EDGE))
    o.append('<rect x="%.1f" y="%.1f" width="%.1f" height="16" rx="4" fill="#F3F4F6" stroke="%s" stroke-width="1.5"/>' % (X(-0.80), Y(BENCH), 1.34 * S, EDGE))
    for bx in (-0.62, 0.36):
        o.append('<rect x="%.1f" y="%.1f" width="12" height="%.1f" fill="#F3F4F6" stroke="%s" stroke-width="1.5"/>' % (X(bx) - 6, Y(BENCH) + 16, Y(FLOOR) - Y(BENCH) - 12, EDGE))
    # decorative body
    o.append('<path d="%s" fill="%s" stroke="%s" stroke-width="1.5" stroke-linejoin="round"/>' % (silhouette(cx, cy), BODY, EDGE))
    hx, hy, ex, ey = k['x_t'][i], k['y_t'][i], k['ex'][i], k['ey'][i]
    # bar path trace
    pts = ' '.join('%.1f,%.1f' % (X(k['x_t'][j]), Y(k['y_t'][j])) for j in range(trace_upto + 1))
    o.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>' % (pts, PATH))
    # modelled arm
    o.append('<g stroke="%s" fill="none" stroke-linecap="round" stroke-linejoin="round">' % INK)
    o.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke-width="7"/>' % (X(0), Y(0), X(ex), Y(ey)))
    o.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke-width="6"/>' % (X(ex), Y(ey), X(hx), Y(hy)))
    o.append('</g>')
    # bar seen end on, with plates
    o.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="#EEF0F2" stroke="#9CA3AF" stroke-width="1.5"/>' % (X(hx), Y(hy), 0.20 * S))
    o.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="#E5E7EB" stroke="#9CA3AF" stroke-width="1.5"/>' % (X(hx), Y(hy), 0.15 * S))
    o.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s"/>' % (X(hx), Y(hy), 0.028 * S, INK))
    for px, py, r in ((0, 0, 9), (ex, ey, 8)):
        o.append('<circle cx="%.1f" cy="%.1f" r="%d" fill="#FFFFFF" stroke="%s" stroke-width="3"/>' % (X(px), Y(py), r, INK))
    # moment arm dimension lines
    top = hy + 0.20 + 0.09
    o.append('<g stroke="%s" stroke-width="1" stroke-dasharray="3 4">' % ACCENT)
    o.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (X(0), Y(0) - 12, X(0), Y(top) - 4))
    o.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (X(hx), Y(hy) - 0.20 * S - 4, X(hx), Y(top) - 4))
    o.append('</g>')
    o.append(dim(0, hx, top, 'shoulder moment arm %.2f m' % abs(hx), cx, cy))
    yb = top + 0.15
    o.append('<g stroke="%s" stroke-width="1" stroke-dasharray="3 4">' % ACCENT)
    o.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (X(ex), Y(ey) - 10, X(ex), Y(yb) - 4))
    o.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (X(hx), Y(top) - 8, X(hx), Y(yb) - 4))
    o.append('</g>')
    o.append(dim(ex, hx, yb, 'elbow moment arm %.2f m' % abs(hx - ex), cx, cy))
    # readouts, fixed positions
    t = k['t'][i]
    phase = 'lowering' if t < k['te'] - 1e-6 else ('chest touch' if t < k['te'] + 0.05 else ('press' if t < k['rep_end'] else 'lockout'))
    o.append(text(ox + 710, 96, '%.2f s' % t, 22, INK, 500, 'end', 'style="font-variant-numeric:tabular-nums"'))
    o.append(text(ox + 710, 128, phase, 18, MUTED, 400, 'end'))
    rows = [('Bar height', '%.2f m' % k['height'][i]), ('Bar speed', '%+.2f m/s' % k['v'][i]),
            ('Bar power', '%.0f W' % k['power'][i]), ('Shoulder torque', '%.0f N m' % k['sh_tq'][i]),
            ('Elbow torque', '%.0f N m' % k['el_tq'][i])]
    y0 = 790
    o.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="1"/>' % (ox + 80, y0 - 30, ox + 720, y0 - 30, EDGE))
    for j, (lab, val) in enumerate(rows):
        xx = ox + 80 + j * 128
        o.append(text(xx, y0, lab, 15, MUTED, 400))
        o.append(text(xx, y0 + 34, val, 24, INK, 500, 'start', 'style="font-variant-numeric:tabular-nums"'))
    return '\n'.join(o)


def frame_svg(ks, idx, titles, subs):
    """Full two panel SVG frame comparing textbook and CEM at indices idx."""
    o = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (W, PH, W, PH)]
    o.append('<rect width="100%" height="100%" fill="#FFFFFF"/>')
    o.append('<line x1="800" y1="70" x2="800" y2="840" stroke="#EEF0F2" stroke-width="1.5"/>')
    for p in range(2):
        o.append(panel(ks[p], idx[p], p * 800, titles[p], subs[p], idx[p]))
    o.append('</svg>')
    return '\n'.join(o)


def render(svg, png, w, h, scale=1):
    """Rasterize an SVG string to a PNG file using headless Chrome."""
    src = png + '.svg'
    open(src, 'w').write(svg)
    subprocess.run(['google-chrome', '--headless=new', '--disable-gpu', '--hide-scrollbars', '--no-sandbox',
                    '--force-device-scale-factor=%s' % scale, '--window-size=%d,%d' % (w, h),
                    '--screenshot=' + os.path.abspath(png), 'file://' + os.path.abspath(src)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(src)


if __name__ == '__main__':
    env = sim.Bench()
    fin = pd.read_csv('results/rl_final.csv')
    learned = fin[fin.method == 'CEM untuned'][sim.NAMES].mean().values
    raw = [kinematics(sim.DEFAULT, env), kinematics(learned, env)]
    T = max(r['t'][-1] for r in raw)
    ks = [resample(r, T) for r in raw]
    titles = ['Textbook', 'CEM technique']
    subs = ['touch %.3f m, grip %.2f x shoulder width, lowering %.2f s' % (a[0], a[2], a[3]) for a in (sim.DEFAULT, learned)]
    n = len(ks[0]['t'])
    still_ks = []
    for nm, r in zip(titles, raw):
        it = int(np.argmin(np.abs(r['t'] - r['te'])))
        d = {key: np.array([r[key][it]]) for key in ['t', 'x_t', 'y_t', 'ex', 'ey', 'ez', 'sh_tq', 'el_tq', 'v', 'power', 'height']}
        d['t'] = np.array([r['te']])
        d.update(te=r['te'], tc=r['tc'], end=r['t'][-1], rep_end=r['total'], dz=r['dz'])
        still_ks.append(d)
        print('%s at chest touch: shoulder moment arm %.2f m, elbow moment arm %.2f m, shoulder torque %.1f N m, elbow torque %.1f N m'
              % (nm, abs(d['x_t'][0]), abs(d['x_t'][0] - d['ex'][0]), d['sh_tq'][0], d['el_tq'][0]))
    still = frame_svg(still_ks, [0, 0], titles, subs)
    open('figs/stick_touch.svg', 'w').write(still)
    render(still, 'figs/stick_touch.png', W, PH, 1.5)
    os.makedirs('/tmp/frames', exist_ok=True)
    shutil.rmtree('/tmp/frames'); os.makedirs('/tmp/frames')
    for f in range(n):
        render(frame_svg(ks, [f, f], titles, subs), '/tmp/frames/f%04d.png' % f, W, PH, 1)
    for f in range(n, n + 20):
        shutil.copy('/tmp/frames/f%04d.png' % (n - 1), '/tmp/frames/f%04d.png' % f)
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-framerate', str(FPS), '-i', '/tmp/frames/f%04d.png',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', 'figs/stick_lift.mp4'], check=True)
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-framerate', str(FPS), '-i', '/tmp/frames/f%04d.png',
                    '-vf', 'fps=15,scale=1200:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse',
                    'figs/stick_lift.gif'], check=True)
    print('frames', n, 'seconds %.2f' % (T))
