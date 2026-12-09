"""Takens embedding explainer video (1080x1080, 30 fps) for LinkedIn.
Usage: python takens_video.py preview   -> saves preview frames
       python takens_video.py render    -> renders all scenes to MP4 (requires ffmpeg)
"""
import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

W = H = 1080; DPI = 100; FPS = 30
BG = '#0F1A22'; TEXT = '#E9E4DA'; MUTED = '#8A97A0'; GRIDC = '#2A3A46'
ORANGE = '#E07A4F'; BLUE = '#5FA8D3'; YELLOW = '#D9A441'; GREEN = '#8DBE5A'
plt.rcParams['font.family'] = 'Inter'
BGRGB = (np.array(matplotlib.colors.to_rgb(BG)) * 255).astype(np.float32)
OUT = os.path.dirname(os.path.abspath(__file__))

# ---------- data: Lorenz system and delay embedding ----------
def lorenz(t, s, sig=10.0, rho=28.0, b=8.0 / 3.0):
    x, y, z = s
    return [sig * (y - x), x * (rho - z) - y, x * y - b * z]

DT = 0.01
T = np.arange(0, 90, DT)
sol = solve_ivp(lorenz, (0, 90), [1.0, 1.0, 1.0], t_eval=T, method='DOP853', rtol=1e-10, atol=1e-12)
XYZ = sol.y.T[1000:]                 # drop the transient
x = XYZ[:, 0]
TAU = int(os.environ.get('TAU_STEPS', 10))  # delay in steps of DT (10 -> tau = 0.1)
EMB = np.stack([x[2 * TAU:], x[TAU:-TAU], x[:-2 * TAU]], 1)   # [x(t), x(t-tau), x(t-2tau)]
ORIG = XYZ[2 * TAU:]                 # original state at the same instants

def ease_in(f, p):
    return np.clip(f, 0, 1) ** p

def ramp(i, a, b):
    """0 before frame a, 1 after frame b, linear in between."""
    return float(np.clip((i - a) / max(b - a, 1), 0, 1))

def new_fig():
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    return fig

def ax3d(fig, rect, data):
    ax = fig.add_axes(rect, projection='3d')
    ax.set_facecolor(BG); ax.set_axis_off()
    lo, hi = data.min(0), data.max(0)
    pad = 0.04 * (hi - lo)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1]); ax.set_zlim(lo[2] - pad[2], hi[2] + pad[2])
    ax.set_box_aspect((1, 1, 1), zoom=1.15)
    return ax

def triad(ax, data, labels, colors, frac=0.28, fs=18):
    lo, hi = data.min(0), data.max(0)
    span = hi - lo
    o = lo
    ends = [o + np.array([span[0] * frac, 0, 0]), o + np.array([0, span[1] * frac, 0]), o + np.array([0, 0, span[2] * frac])]
    for e, lab, c in zip(ends, labels, colors):
        ax.plot([o[0], e[0]], [o[1], e[1]], [o[2], e[2]], color=c, lw=1.6, alpha=0.9)
        ax.text(*(o + 1.18 * (e - o)), lab, color=c, fontsize=fs, ha='center', va='center', fontweight='bold')

def grab(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()

def fade(img, i, n, fin=12, fout=12):
    f = min(1.0, (i + 1) / fin) * min(1.0, (n - i) / fout)
    if f >= 1.0:
        return img
    return (img.astype(np.float32) * f + BGRGB * (1 - f)).astype(np.uint8)

def caption(fig, top, sub=None, ytop=0.935, sizes=(32, 24)):
    t1 = fig.text(0.5, ytop, top, color=TEXT, fontsize=sizes[0], fontweight='bold', ha='center', va='center')
    t2 = fig.text(0.5, ytop - 0.052, sub, color=MUTED, fontsize=sizes[1], ha='center', va='center') if sub else None
    return t1, t2

# ---------- scenes: each is (n_frames, setup) where setup(fig) returns draw(i) ----------
def scene_hook(fig):
    n = 135
    ax = ax3d(fig, [0.0, 0.0, 1.0, 1.0], XYZ[:6000])
    ax.plot(*XYZ[:6000].T, color=BLUE, lw=0.7, alpha=0.13)
    t1 = fig.text(0.5, 0.62, 'Com uma única variável,', color=TEXT, fontsize=50, fontweight='bold', ha='center', va='center')
    t2 = fig.text(0.5, 0.53, 'dá para reconstruir', color=TEXT, fontsize=50, fontweight='bold', ha='center', va='center')
    t3 = fig.text(0.5, 0.44, 'o sistema inteiro.', color=ORANGE, fontsize=50, fontweight='bold', ha='center', va='center')
    t4 = fig.text(0.5, 0.17, 'O Teorema de Takens em menos de 1 minuto', color=MUTED, fontsize=24, ha='center', va='center')
    def draw(i):
        ax.view_init(elev=18, azim=-60 + 0.25 * i)
        t1.set_alpha(ramp(i, 4, 18)); t2.set_alpha(ramp(i, 22, 36)); t3.set_alpha(ramp(i, 40, 54)); t4.set_alpha(ramp(i, 64, 78))
        return fade(grab(fig), i, n, fin=1)
    return n, draw

def scene_lorenz(fig):
    n = 300
    caption(fig, 'O sistema de Lorenz: um clássico do caos', 'três variáveis (x, y, z) que evoluem juntas no tempo')
    ax = ax3d(fig, [0.0, 0.0, 1.0, 0.86], XYZ[:6000])
    triad(ax, XYZ[:6000], ['x', 'y', 'z'], [ORANGE, YELLOW, GREEN])
    ln, = ax.plot([], [], [], color=BLUE, lw=1.0, alpha=0.6)
    tr, = ax.plot([], [], [], color=ORANGE, lw=2.4)
    hd, = ax.plot([], [], [], 'o', color=ORANGE, ms=9)
    def draw(i):
        f = i / (n - 1)
        k = int(150 + 5300 * ease_in(f, 1.35))
        P = XYZ[:k]
        ln.set_data_3d(*P.T); tr.set_data_3d(*P[-70:].T); hd.set_data_3d(*P[-1:].T)
        ax.view_init(elev=18, azim=-60 + 75 * f)
        return fade(grab(fig), i, n)
    return n, draw

def scene_onlyx(fig):
    n = 210
    fig.text(0.5, 0.86, 'Agora imagine que só dá para', color=TEXT, fontsize=34, fontweight='bold', ha='center', va='center')
    fig.text(0.5, 0.805, 'medir uma variável: x(t)', color=ORANGE, fontsize=34, fontweight='bold', ha='center', va='center')
    s1 = fig.text(0.5, 0.18, 'Sem y. Sem z. Só um sinal.', color=MUTED, fontsize=26, ha='center', va='center')
    s2 = fig.text(0.5, 0.18, 'Parece só ruído bagunçado… certo?', color=MUTED, fontsize=26, ha='center', va='center')
    ax = fig.add_axes([0.08, 0.30, 0.84, 0.40]); ax.set_facecolor(BG)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    win = 800
    ax.set_xlim(0, win); ax.set_ylim(-21, 21)
    ax.axhline(0, color=GRIDC, lw=1)
    ax.text(-12, 18, 'x(t)', color=ORANGE, fontsize=22, fontweight='bold', ha='right', va='center')
    ln, = ax.plot([], [], color=ORANGE, lw=2.6)
    hd, = ax.plot([], [], 'o', color=ORANGE, ms=10)
    start = 2000
    def draw(i):
        j = start + 4 * i
        seg = x[j - win:j]
        ln.set_data(np.arange(win), seg); hd.set_data([win - 1], [seg[-1]])
        a = ramp(i, 105, 120)
        s1.set_alpha(1 - a); s2.set_alpha(a)
        return fade(grab(fig), i, n)
    return n, draw

def scene_embed(fig):
    n = 420
    fig.text(0.5, 0.945, 'O truque: usar cópias atrasadas do próprio sinal', color=TEXT, fontsize=30, fontweight='bold', ha='center', va='center')
    fig.text(0.5, 0.895, 'cada ponto = [ x(t),  x(t−τ),  x(t−2τ) ]', color=MUTED, fontsize=26, ha='center', va='center')
    # series panel
    a2 = fig.add_axes([0.08, 0.66, 0.84, 0.19]); a2.set_facecolor(BG)
    for s in a2.spines.values(): s.set_visible(False)
    a2.set_xticks([]); a2.set_yticks([])
    win = max(80, 3 * TAU + 30)
    a2.set_xlim(0, win); a2.set_ylim(-23, 27)
    a2.axhline(0, color=GRIDC, lw=1)
    sl, = a2.plot([], [], color=ORANGE, lw=2.2, alpha=0.9)
    marks = []
    for c, lab in [(ORANGE, 't'), (YELLOW, 't−τ'), (GREEN, 't−2τ')]:
        vl = a2.axvline(0, color=c, lw=1.4, alpha=0.7, ls='--')
        dot, = a2.plot([], [], 'o', color=c, ms=11)
        tx = a2.text(0, 24.5, lab, color=c, fontsize=19, fontweight='bold', ha='center', va='center')
        marks.append((vl, dot, tx))
    # 3D reconstruction
    ax = ax3d(fig, [0.0, -0.02, 1.0, 0.68], EMB[:3200])
    triad(ax, EMB[:3200], ['x(t)', 'x(t−τ)', 'x(t−2τ)'], [ORANGE, YELLOW, GREEN], fs=17)
    ln, = ax.plot([], [], [], color=GREEN, lw=1.0, alpha=0.6)
    tr, = ax.plot([], [], [], color=GREEN, lw=2.4)
    hd, = ax.plot([], [], [], 'o', color=TEXT, ms=9)
    def draw(i):
        f = i / (n - 1)
        m = int(2 + 3100 * ease_in(f, 2.3))          # embedded points so far
        j = m + 2 * TAU                               # index of "t" in x
        lo = max(0, j - win + 12)
        seg = x[lo:j + 12]
        sl.set_data(np.arange(len(seg)), seg)
        for k, (vl, dot, tx) in enumerate(marks):
            pos = j - k * TAU - lo
            vl.set_xdata([pos, pos]); dot.set_data([pos], [x[j - k * TAU]]); tx.set_x(pos)
        P = EMB[:m]
        ln.set_data_3d(*P.T); tr.set_data_3d(*P[-50:].T); hd.set_data_3d(*P[-1:].T)
        ax.view_init(elev=20, azim=-55 + 50 * f)
        return fade(grab(fig), i, n)
    return n, draw

def scene_compare(fig):
    n = 240
    caption(fig, 'Mesma estrutura. Mesma dinâmica.', 'a reconstrução preserva a topologia e a dinâmica do original', sizes=(36, 24))
    fig.text(0.25, 0.79, 'Original: x, y, z', color=BLUE, fontsize=24, fontweight='bold', ha='center', va='center')
    fig.text(0.75, 0.79, 'Reconstruído: só x(t)', color=GREEN, fontsize=24, fontweight='bold', ha='center', va='center')
    N = 4500
    axL = ax3d(fig, [-0.02, 0.06, 0.54, 0.70], ORIG[:N]); axR = ax3d(fig, [0.48, 0.06, 0.54, 0.70], EMB[:N])
    axL.plot(*ORIG[:N].T, color=BLUE, lw=0.6, alpha=0.55); axR.plot(*EMB[:N].T, color=GREEN, lw=0.6, alpha=0.55)
    trs = []
    for a, D in [(axL, ORIG), (axR, EMB)]:
        tr, = a.plot([], [], [], color=ORANGE, lw=2.6); hd, = a.plot([], [], [], 'o', color=ORANGE, ms=9)
        trs.append((tr, hd, D))
    fig.text(0.5, 0.06, 'o ponto laranja é o mesmo instante nos dois', color=MUTED, fontsize=21, ha='center', va='center')
    def draw(i):
        f = i / (n - 1)
        k = 300 + 7 * i
        for tr, hd, D in trs:
            tr.set_data_3d(*D[k - 80:k].T); hd.set_data_3d(*D[k - 1:k].T)
        axL.view_init(elev=18, azim=-60 + 50 * f); axR.view_init(elev=20, azim=-55 + 50 * f)
        return fade(grab(fig), i, n)
    return n, draw

def scene_close(fig):
    n = 195
    ax = ax3d(fig, [0.0, 0.0, 1.0, 1.0], XYZ[:6000])
    ax.plot(*XYZ[:6000].T, color=BLUE, lw=0.7, alpha=0.07)
    L = [fig.text(0.5, 0.76, 'Isso é o Teorema de Takens (1981).', color=TEXT, fontsize=36, fontweight='bold', ha='center', va='center'),
         fig.text(0.5, 0.65, 'É a base do Empirical Dynamic Modeling,', color=TEXT, fontsize=28, ha='center', va='center'),
         fig.text(0.5, 0.60, 'método que usei no meu mestrado para', color=TEXT, fontsize=28, ha='center', va='center'),
         fig.text(0.5, 0.55, 'prever a demanda de energia elétrica.', color=ORANGE, fontsize=28, fontweight='bold', ha='center', va='center'),
         fig.text(0.5, 0.36, 'Piero Ruzzi Ramalho', color=TEXT, fontsize=34, fontweight='bold', ha='center', va='center'),
         fig.text(0.5, 0.31, 'Matemática Aplicada · UNICAMP', color=MUTED, fontsize=24, ha='center', va='center'),
         fig.text(0.5, 0.17, 'código completo nos comentários ↓', color=MUTED, fontsize=22, ha='center', va='center')]
    starts = [4, 30, 40, 50, 80, 88, 110]
    def draw(i):
        ax.view_init(elev=18, azim=-60 + 0.25 * i)
        for t, s in zip(L, starts):
            t.set_alpha(ramp(i, s, s + 14))
        return fade(grab(fig), i, n, fout=20)
    return n, draw

SCENES = [('s1_hook', scene_hook), ('s2_lorenz', scene_lorenz), ('s3_onlyx', scene_onlyx),
          ('s4_embed', scene_embed), ('s5_compare', scene_compare), ('s6_close', scene_close)]

def render_scene(name, fn):
    fig = new_fig(); n, draw = fn(fig)
    tmp = os.path.join(OUT, f'{name}_tau{TAU}.tmp.mp4'); final = os.path.join(OUT, f'{name}_tau{TAU}.mp4')
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
           '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-r', str(FPS), tmp]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        p.stdin.write(draw(i).tobytes())
    p.stdin.close(); rc = p.wait(); plt.close(fig)
    if rc == 0:
        os.replace(tmp, final)
    return final, n

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'preview'
    if mode == 'preview':
        picks = {'s1_hook': [100], 's2_lorenz': [290], 's3_onlyx': [160], 's4_embed': [60, 200, 400], 's5_compare': [150], 's6_close': [180]}
        from PIL import Image
        for name, fn in SCENES:
            fig = new_fig(); n, draw = fn(fig)
            for i in picks[name]:
                Image.fromarray(draw(i)).save(os.path.join(OUT, f'prev_{name}_{i}.png'))
            plt.close(fig)
    else:
        only = sys.argv[2:] or [s[0] for s in SCENES]
        for name, fn in SCENES:
            if name in only:
                f, n = render_scene(name, fn); print(name, n, 'frames ->', f, flush=True)
