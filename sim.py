"""太陽-地球-月 三体シミュレーション動画 (月の質量などを仮想化)
使い方: python sim.py [月/地球の質量比 q] [出力ファイル名]
単位: G*M_sun=1, 地球軌道半径=1, 公転周期=2π
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib import font_manager

for f in ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "AppleGothic"]:
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break

import argparse
ap = argparse.ArgumentParser(description="月質量を変えて太陽-地球-月の動画を作る")
ap.add_argument("q", type=float, nargs="?", default=0.0123, help="月/地球の質量比 (実際は0.0123)")
ap.add_argument("-o", "--out", default=None, help="出力mp4 (既定: earth_moon_q<q>.mp4)")
ap.add_argument("--duration", type=int, default=50, help="動画の長さ[秒]")
ap.add_argument("--years", type=float, default=3.0, help="シミュレーション年数")
ap.add_argument("-d", "--dist", type=float, default=0.4, help="地球-月距離 [ヒル半径の何倍か] (0.5超は不安定)")
ap.add_argument("-K", "--zoom", type=float, default=None, help="左図での相対距離の拡大率 (既定: 月が見やすい大きさになる値)")
ap.add_argument("--earth-fixed", action="store_true", help="右図を地球固定(地球中心)の座標系にする")
args = ap.parse_args()
q = args.q
out = args.out or f"earth_moon_q{q:g}{'_fixed' if args.earth_fixed else ''}.mp4"

# ---- 物理パラメータ ------------------------------------------------
M = 1.0
mE = 3.0e-6                    # 地球質量/太陽質量 (実際の値)
mm = q * mE                    # 月質量 (誇張)
mt = mE + mm
rH = (mt / (3 * M)) ** (1 / 3)  # ヒル半径 (a=1)
d = args.dist * rH                  # 地球-月距離 (実際の月は約0.26 rH; 安定な順行軌道)
K = args.zoom if args.zoom else 0.055 / d                   # 左図での相対距離の拡大率 (見やすさのため)

mass = np.array([M, mE, mm])
vcirc = np.sqrt(M / 1.0)
vrel = np.sqrt(mt / d)
rcm = np.array([1.0, 0.0]); vcm = np.array([0.0, vcirc])
pos = np.array([[0.0, 0.0],
                rcm - np.array([mm / mt * d, 0]),
                rcm + np.array([mE / mt * d, 0])])
vel = np.array([[0.0, 0.0],
                vcm - np.array([0, mm / mt * vrel]),
                vcm + np.array([0, mE / mt * vrel])])
vel[0] = -(mass[1:, None] * vel[1:]).sum(0) / M  # 全運動量 0

def acc(p):
    a = np.zeros_like(p)
    for i in range(3):
        for j in range(3):
            if i != j:
                r = p[j] - p[i]
                a[i] += mass[j] * r / np.linalg.norm(r) ** 3
    return a

# ---- 数値積分 (速度ベルレ法: 記号的で長時間でもエネルギーが安定) ------
years = args.years
T = 2 * np.pi * years
dt = 1.0e-4 * 2
nsteps = int(T / dt)
FPS, DUR = 30, args.duration
nframes = FPS * DUR
every = nsteps // nframes
traj = np.empty((nframes + 1, 3, 2))
a = acc(pos)
k = 0
for s in range(nframes * every + 1):
    if s % every == 0 and k <= nframes:
        traj[k] = pos; k += 1
    vel += 0.5 * dt * a
    pos = pos + dt * vel
    a = acc(pos)
    vel += 0.5 * dt * a
print("steps", nsteps, "frames", nframes, "rH", rH, "d", d, "K", K)

S, E, Mo = traj[:, 0], traj[:, 1], traj[:, 2]
CM = (mE * E + mm * Mo) / mt                 # 地球-月 重心
E_rel, M_rel = E - CM, Mo - CM               # 重心まわりの座標
if args.earth_fixed:
    E_B, M_B = np.zeros_like(E), Mo - E          # 右図: 地球が原点
else:
    E_B, M_B = E_rel, M_rel
E_vis = CM + K * E_rel                       # 左図用 (相対距離を拡大)
M_vis = CM + K * M_rel

# ---- 描画 ----------------------------------------------------------
bg, fg = "#0b0f1a", "#e8ecf4"
cE, cM, cS, cC = "#4fa3ff", "#d7d7d7", "#ffcc33", "#ff6f91"
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=bg)
axA = fig.add_axes([0.02, 0.06, 0.52, 0.86], facecolor=bg)
axB = fig.add_axes([0.57, 0.06, 0.41, 0.73], facecolor=bg)
for ax in (axA, axB):
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color("#2a3350")

fig.text(0.02, 0.955, f"太陽のまわりの地球と月 ― 月の質量などを地球の {q:g} 倍に誇張",
         color=fg, fontsize=17, weight="bold", va="center")
fig.text(0.57, 0.84, ("地球固定の座標系 (実際の縮尺)" if args.earth_fixed else "地球‐月の重心系 (実際の縮尺)"), color=fg, fontsize=13, va="center")
fig.text(0.57, 0.80, f"ヒル半径の {args.dist:g} 倍の距離を周回", color="#8fa0c8", fontsize=10, va="center")
fig.text(0.02, 0.02, f"左図: 地球‐月の相対距離を {K:.0f} 倍に拡大するなどして表示 (実際は軌道半径の約 {d:.4f})。"
         "  質量比 太陽:地球 = 1 : 3×10$^{-6}$", color="#8fa0c8", fontsize=9.5, va="center")

# 左図: 太陽中心
axA.set_xlim(-1.18, 1.18)
axA.set_ylim(-1.18, 1.18)
th = np.linspace(0, 2 * np.pi, 400)
axA.plot(np.cos(th), np.sin(th), color="#26304d", lw=0.8, ls=":")
axA.plot(0, 0, "o", color=cS, ms=26, zorder=3)
axA.plot(0, 0, "o", color="#ffe58a", ms=16, zorder=4, alpha=.8)
axA.text(0, -0.1, "太陽", color=cS, ha="center", va="top", fontsize=10)

lcE_A = LineCollection([], colors=cE, lw=1.6); axA.add_collection(lcE_A)
lcM_A = LineCollection([], colors=cM, lw=1.2); axA.add_collection(lcM_A)
(pE_A,) = axA.plot([], [], "o", color=cE, ms=9, zorder=5)
(pM_A,) = axA.plot([], [], "o", color=cM, ms=6 + 3 * q ** (1 / 3), zorder=5)
(link_A,) = axA.plot([], [], "-", color="#506090", lw=0.8, zorder=4)
(pC_A,) = axA.plot([], [], "+", color=cC, ms=8, mew=1.5, zorder=6)

# 右図: 重心系
R = (1.3 if args.earth_fixed else 1.45) * d
axB.set_xlim(-R, R)
axB.set_ylim(-R, R)
rM, rE = d * mE / mt, d * mm / mt
if args.earth_fixed:
    axB.plot(d * np.cos(th), d * np.sin(th), color="#2f3a5a", lw=0.8, ls=":")
else:
    axB.plot(rM * np.cos(th), rM * np.sin(th), color="#2f3a5a", lw=0.8, ls=":")
    axB.plot(rE * np.cos(th), rE * np.sin(th), color="#2f3a5a", lw=0.8, ls=":")
lcE_B = LineCollection([], colors=cE, lw=1.8); axB.add_collection(lcE_B)
lcM_B = LineCollection([], colors=cM, lw=1.4); axB.add_collection(lcM_B)
(pE_B,) = axB.plot([], [], "o", color=cE, ms=18, zorder=5)
(pM_B,) = axB.plot([], [], "o", color=cM, ms=11 + 7 * q ** (1 / 3) * 0.6, zorder=5)
(link_B,) = axB.plot([], [], "-", color="#506090", lw=0.8)
if not args.earth_fixed:
    axB.plot(0, 0, "+", color=cC, ms=12, mew=2, zorder=6)
    axB.text(0, 0.07 * d, "重心", color=cC, ha="center", fontsize=9)
txt = fig.text(0.57, 0.035, "", color=fg, fontsize=12, va="center")

TR = 90   # 軌跡の長さ(フレーム)
def seg(P, i0, i1):
    pts = P[i0:i1 + 1]
    if len(pts) < 2:
        return np.empty((0, 2, 2))
    return np.stack([pts[:-1], pts[1:]], axis=1)

def fade(n, c):
    from matplotlib.colors import to_rgba
    base = np.array(to_rgba(c)); cols = np.tile(base, (n, 1))
    cols[:, 3] = np.linspace(0.05, 1, n) if n else []
    return cols

def update(i):
    i0 = max(0, i - TR)
    for lc, P, c in ((lcE_A, E_vis, cE), (lcM_A, M_vis, cM)):
        s = seg(P, i0, i); lc.set_segments(s); lc.set_color(fade(len(s), c))
    for lc, P, c in ((lcE_B, E_B, cE), (lcM_B, M_B, cM)):
        s = seg(P, i0, i); lc.set_segments(s); lc.set_color(fade(len(s), c))
    pE_A.set_data([E_vis[i, 0]], [E_vis[i, 1]]); pM_A.set_data([M_vis[i, 0]], [M_vis[i, 1]])
    link_A.set_data([E_vis[i, 0], M_vis[i, 0]], [E_vis[i, 1], M_vis[i, 1]])
    pC_A.set_data([CM[i, 0]], [CM[i, 1]])
    pE_B.set_data([E_B[i, 0]], [E_B[i, 1]]); pM_B.set_data([M_B[i, 0]], [M_B[i, 1]])
    link_B.set_data([E_B[i, 0], M_B[i, 0]], [E_B[i, 1], M_B[i, 1]])
    t = i / nframes * years
    txt.set_text(f"経過 {t*365.25:4.0f} 日 ({t:4.2f} 年)   月/地球質量比 {q:g}")
    return []

anim = FuncAnimation(fig, update, frames=nframes + 1, blit=False)
anim.save(out, writer=FFMpegWriter(fps=FPS, bitrate=6000, codec="libx264",
          extra_args=["-pix_fmt", "yuv420p"]))
print("saved", out)
