"""sim.py の全パラメタを指定して、任意の時刻の静止画(PNG)を描く GUI。
使い方: ./venv/bin/python simgui.py [--browser]   → アプリ窓が開く (pywebview。無ければブラウザ)
依存: numpy, matplotlib, pywebview (Qt 不要)。
物理計算と図のレイアウトは sim.py と同じ (sim.py は変更しない)。
"""
import argparse, io, json, os, shutil, sys, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib import font_manager, rcParams

for f in ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "AppleGothic"]:
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        rcParams["font.family"] = f
        break

# 既定値 = sim.py と同じ。type: f=float, i=int, b=bool, s=色/文字列, "fn"=空欄可(自動)
DEFAULTS = dict(
    q=0.3, dist=0.26, zoom="", earth_fixed=False, years=1.0, duration=30,
    mE=3.0e-6, dt=2.0e-4, fps=30, trail=90, frame_frac=1.0,
    width=12.8, height=7.2, dpi=100,
    bg="#0b0f1a", fg="#e8ecf4", cE="#4fa3ff", cM="#d7d7d7", cS="#ffcc33", cC="#ff6f91",
)
LIMITS = dict(q=(0, 1e3), dist=(1e-3, 5), years=(1e-3, 50), duration=(1, 600), mE=(1e-9, 1e-2),
              dt=(1e-6, 1e-2), fps=(1, 120), trail=(0, 100000), frame_frac=(0, 1),
              width=(2, 30), height=(2, 20), dpi=(20, 300))
MAX_STEPS = 3_000_000
AU_KM, MSUN_KG = 1.495978707e8, 1.98847e30
DAY_PER_UNIT = 365.25 / (2 * np.pi)      # 時間の単位 1 = 約 58.13 日

_lock = threading.Lock()
_simlock = threading.RLock()
_cache = {"key": None, "val": None}


def parse(qs):
    p = dict(DEFAULTS)
    for k, d in DEFAULTS.items():
        if k not in qs:
            continue
        v = qs[k][0]
        if k == "earth_fixed":
            p[k] = v in ("1", "true", "on")
        elif k == "zoom":
            p[k] = "" if v.strip() == "" else float(v)
        elif isinstance(d, str):
            p[k] = v
        elif isinstance(d, int):
            p[k] = int(float(v))
        else:
            p[k] = float(v)
    for k, (lo, hi) in LIMITS.items():
        if not lo <= p[k] <= hi:
            raise ValueError(f"{k} は {lo:g} 〜 {hi:g} の範囲で指定してください (指定値 {p[k]:g})")
    if p["zoom"] != "" and p["zoom"] <= 0:
        raise ValueError("zoom は正の数 (または空欄=自動)")
    return p


def simulate(p):
    """sim.py と同じ速度ベルレ積分。軌道 traj[nframes+1, 3, 2] と派生量を返す。"""
    with _simlock:
        return _simulate(p)


def _simulate(p):
    key = tuple(p[k] for k in ("q", "dist", "years", "duration", "mE", "dt", "fps"))
    if _cache["key"] == key:
        return _cache["val"]
    q, M = p["q"], 1.0
    mE = p["mE"]; mm = q * mE; mt = mE + mm
    rH = (mt / (3 * M)) ** (1 / 3)
    d = p["dist"] * rH
    mass = np.array([M, mE, mm])
    vcirc = np.sqrt(M / 1.0); vrel = np.sqrt(mt / d)
    rcm = np.array([1.0, 0.0]); vcm = np.array([0.0, vcirc])
    pos = np.array([[0.0, 0.0], rcm - [mm / mt * d, 0], rcm + [mE / mt * d, 0]])
    vel = np.array([[0.0, 0.0], vcm - [0, mm / mt * vrel], vcm + [0, mE / mt * vrel]])
    vel[0] = -(mass[1:, None] * vel[1:]).sum(0) / M

    def acc(P):
        a = np.zeros_like(P)
        for i in range(3):
            for j in range(3):
                if i != j:
                    r = P[j] - P[i]
                    a[i] += mass[j] * r / np.linalg.norm(r) ** 3
        return a

    T = 2 * np.pi * p["years"]; dt = p["dt"]
    nsteps = int(T / dt)
    nframes = int(p["fps"] * p["duration"])
    every = nsteps // nframes
    if every < 1:
        raise ValueError("dt が大きすぎます (フレーム数 > ステップ数)。dt を小さくするか、動画の長さ/fps を減らしてください")
    if nframes * every > MAX_STEPS:
        raise ValueError(f"計算ステップ数 {nframes*every:,} が上限 {MAX_STEPS:,} を超えます (dt を大きく / years を小さく)")
    traj = np.empty((nframes + 1, 3, 2))
    a = acc(pos); k = 0
    for s in range(nframes * every + 1):
        if s % every == 0 and k <= nframes:
            traj[k] = pos; k += 1
        vel += 0.5 * dt * a
        pos = pos + dt * vel
        a = acc(pos)
        vel += 0.5 * dt * a
    val = dict(traj=traj, mE=mE, mm=mm, mt=mt, rH=rH, d=d, nframes=nframes, nsteps=nsteps)
    _cache.update(key=key, val=val)
    return val


def fade(n, c):
    cols = np.tile(np.array(to_rgba(c)), (n, 1))
    if n:
        cols[:, 3] = np.linspace(0.05, 1, n)
    return cols


def seg(P, i0, i1):
    pts = P[i0:i1 + 1]
    if len(pts) < 2:
        return np.empty((0, 2, 2))
    return np.stack([pts[:-1], pts[1:]], axis=1)


def build(p):
    """図を組み立て、(fig, update(i), sim, K) を返す。update(i) で i 番目のフレームにする。"""
    sim = simulate(p)
    q, mE, mm, mt, d = p["q"], sim["mE"], sim["mm"], sim["mt"], sim["d"]
    nframes, traj = sim["nframes"], sim["traj"]
    K = p["zoom"] if p["zoom"] != "" else 0.055 / d
    ef = p["earth_fixed"]
    S, E, Mo = traj[:, 0], traj[:, 1], traj[:, 2]
    CM = (mE * E + mm * Mo) / mt
    E_rel, M_rel = E - CM, Mo - CM
    E_B, M_B = (np.zeros_like(E), Mo - E) if ef else (E_rel, M_rel)
    E_vis, M_vis = CM + K * E_rel, CM + K * M_rel

    bg, fg, cE, cM, cS, cC = (p[k] for k in ("bg", "fg", "cE", "cM", "cS", "cC"))
    fig = Figure(figsize=(p["width"], p["height"]), dpi=p["dpi"], facecolor=bg)
    FigureCanvasAgg(fig)
    axA = fig.add_axes([0.02, 0.06, 0.52, 0.86], facecolor=bg)
    axB = fig.add_axes([0.57, 0.06, 0.41, 0.73], facecolor=bg)
    for ax in (axA, axB):
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#2a3350")
    fig.text(0.02, 0.955, f"太陽のまわりの地球と月 ― 月の質量を地球の{q:g} 倍などを変化させた場合の仮想的運動",
             color=fg, fontsize=17, weight="bold", va="center")
    fig.text(0.57, 0.84, "地球固定の座標系 (実際の縮尺)" if ef else "地球‐月の重心系 (実際の縮尺)",
             color=fg, fontsize=13, va="center")
    fig.text(0.57, 0.80, f"ヒル半径の {p['dist']:g} 倍の距離を周回", color="#8fa0c8", fontsize=10, va="center")
    fig.text(0.02, 0.02, f"左図: 地球‐月の相対距離を {K:.0f} 倍に拡大して表示 (実際は軌道半径の約 {d:.4f})。"
             f"  質量比 太陽:地球 = 1 : {mE:.3g}", color="#8fa0c8", fontsize=9.5, va="center")

    axA.set_xlim(-1.18, 1.18); axA.set_ylim(-1.18, 1.18)
    th = np.linspace(0, 2 * np.pi, 400)
    axA.plot(np.cos(th), np.sin(th), color="#26304d", lw=0.8, ls=":")
    axA.plot(0, 0, "o", color=cS, ms=26, zorder=3)
    axA.plot(0, 0, "o", color="#ffe58a", ms=16, zorder=4, alpha=.8)
    axA.text(0, -0.1, "太陽", color=cS, ha="center", va="top", fontsize=10)
    lcE_A = LineCollection([], colors=cE, lw=1.6); axA.add_collection(lcE_A)
    lcM_A = LineCollection([], colors=cM, lw=1.2); axA.add_collection(lcM_A)
    pE_A, = axA.plot([], [], "o", color=cE, ms=9, zorder=5)
    pM_A, = axA.plot([], [], "o", color=cM, ms=6 + 3 * q ** (1 / 3), zorder=5)
    link_A, = axA.plot([], [], "-", color="#506090", lw=0.8, zorder=4)
    pC_A, = axA.plot([], [], "+", color=cC, ms=8, mew=1.5, zorder=6)

    R = (1.3 if ef else 1.45) * d
    axB.set_xlim(-R, R); axB.set_ylim(-R, R)
    rM, rE = d * mE / mt, d * mm / mt
    if ef:
        axB.plot(d * np.cos(th), d * np.sin(th), color="#2f3a5a", lw=0.8, ls=":")
    else:
        axB.plot(rM * np.cos(th), rM * np.sin(th), color="#2f3a5a", lw=0.8, ls=":")
        axB.plot(rE * np.cos(th), rE * np.sin(th), color="#2f3a5a", lw=0.8, ls=":")
    lcE_B = LineCollection([], colors=cE, lw=1.8); axB.add_collection(lcE_B)
    lcM_B = LineCollection([], colors=cM, lw=1.4); axB.add_collection(lcM_B)
    pE_B, = axB.plot([], [], "o", color=cE, ms=18, zorder=5)
    pM_B, = axB.plot([], [], "o", color=cM, ms=11 + 7 * q ** (1 / 3) * 0.6, zorder=5)
    link_B, = axB.plot([], [], "-", color="#506090", lw=0.8)
    if not ef:
        axB.plot(0, 0, "+", color=cC, ms=12, mew=2, zorder=6)
        axB.text(0, 0.07 * d, "重心", color=cC, ha="center", fontsize=9)
    txt = fig.text(0.57, 0.035, "", color=fg, fontsize=12, va="center")

    def update(i):
        i0 = max(0, i - int(p["trail"]))
        for lc, P, c in ((lcE_A, E_vis, cE), (lcM_A, M_vis, cM), (lcE_B, E_B, cE), (lcM_B, M_B, cM)):
            s = seg(P, i0, i); lc.set_segments(s); lc.set_color(fade(len(s), c))
        pE_A.set_data([E_vis[i, 0]], [E_vis[i, 1]]); pM_A.set_data([M_vis[i, 0]], [M_vis[i, 1]])
        link_A.set_data([E_vis[i, 0], M_vis[i, 0]], [E_vis[i, 1], M_vis[i, 1]])
        pC_A.set_data([CM[i, 0]], [CM[i, 1]])
        pE_B.set_data([E_B[i, 0]], [E_B[i, 1]]); pM_B.set_data([M_B[i, 0]], [M_B[i, 1]])
        link_B.set_data([E_B[i, 0], M_B[i, 0]], [E_B[i, 1], M_B[i, 1]])
        t = i / nframes * p["years"]
        txt.set_text(f"経過 {t*365.25:4.0f} 日 ({t:4.2f} 年)   月/地球質量比 {q:g}")
        return t

    return fig, update, sim, K


_figcache = {"key": None, "val": None}


def render(p):
    key = tuple(sorted((k, v) for k, v in p.items() if k != "frame_frac"))
    if _figcache["key"] != key:
        _figcache["val"] = None          # 古い図を先に手放す
        _figcache["val"] = build(p)
        _figcache["key"] = key
    fig, update, sim, K = _figcache["val"]
    i = int(round(p["frame_frac"] * sim["nframes"]))
    t = update(i)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=p["bg"])
    d_ = sim["d"]
    info = dict(rH=sim["rH"], d=d_, K=K, steps=sim["nsteps"], frames=sim["nframes"], frame=i, days=t * 365.25,
                km=d_ * AU_KM, period=2 * np.pi * np.sqrt(d_ ** 3 / sim["mt"]) * DAY_PER_UNIT,
                moon_kg=sim["mm"] * MSUN_KG, earth_kg=sim["mE"] * MSUN_KG)
    return buf.getvalue(), info


# ---- 動画の書き出し (バックグラウンドで実行し、進捗を返す) -------------
JOB = {"state": "idle", "done": 0, "total": 0, "out": "", "msg": ""}
_vlock = threading.Lock()


FROZEN = getattr(sys, "frozen", False)
if FROZEN:  # .app 版: 同梱の ffmpeg を使い、動画は ~/Movies に保存する
    _ff = os.path.join(sys._MEIPASS, "ffmpeg")
    if os.path.exists(_ff):
        rcParams["animation.ffmpeg_path"] = _ff
    OUTDIR = os.path.expanduser("~/Movies")
else:
    OUTDIR = "."


def video_name(p):
    base = os.path.join(OUTDIR, f"earth_moon_q{p['q']:g}{'_fixed' if p['earth_fixed'] else ''}_gui")
    out, n = f"{base}.mp4", 1
    while os.path.exists(out):          # 既存ファイルは上書きしない
        out = f"{base}_{n}.mp4"; n += 1
    return out


def make_video(p, out):
    try:
        fig, update, sim, K = build(p)
        n = sim["nframes"] + 1
        JOB.update(state="running", done=0, total=n, out=out, msg="")
        w = FFMpegWriter(fps=int(p["fps"]), bitrate=6000, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
        with w.saving(fig, out, p["dpi"]):
            for i in range(n):
                update(i); w.grab_frame(facecolor=p["bg"]); JOB["done"] = i + 1
        JOB.update(state="done")
    except Exception as e:
        JOB.update(state="error", msg=str(e))


PAGE = r"""<!DOCTYPE html><html lang="ja"><meta charset="utf-8"><title>sim.py パラメタ GUI</title>
<style>
body{margin:0;font:14px -apple-system,"Hiragino Sans",sans-serif;background:#0b0f1a;color:#e8ecf4;display:flex;height:100vh}
#side{width:340px;overflow:auto;padding:12px 14px;background:#121829;border-right:1px solid #2a3350;box-sizing:border-box}
h2{font-size:13px;color:#8fa0c8;margin:14px 0 6px;border-bottom:1px solid #2a3350;padding-bottom:3px}
label{display:flex;align-items:center;justify-content:space-between;margin:5px 0;gap:8px}
label span small{display:block;color:#8fa0c8;font-size:11px}
input[type=number],input[type=text]{width:90px;background:#0b0f1a;color:#e8ecf4;border:1px solid #2a3350;border-radius:4px;padding:3px 5px}
input[type=color]{width:46px;height:24px;border:0;background:none;padding:0}
input[type=range]{width:100%}
#main{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:10px;min-width:0}
#img{max-width:100%;max-height:calc(100vh - 110px);border:1px solid #2a3350}
#status{margin-top:8px;color:#8fa0c8;font-size:12px;min-height:34px;text-align:center}
#err{color:#ff8a8a}
button{background:#2a3a66;color:#e8ecf4;border:1px solid #3d5090;border-radius:5px;padding:5px 10px;cursor:pointer;margin:3px 3px 0 0}
code{display:block;background:#0b0f1a;padding:6px;border-radius:4px;font-size:11px;word-break:break-all;margin-top:6px;user-select:all}
table#ref{font-size:12px;border-collapse:collapse;width:100%}#ref td{padding:2px 4px;border-bottom:1px solid #1d2540;vertical-align:top}#ref td:first-child{color:#8fa0c8}#ref small{color:#8fa0c8}
#derived{font-size:12px;color:#e8ecf4;margin-top:2px}
</style>
<div id="side">
<h2>物理パラメタ</h2>
<label><span>月/地球の質量比 q<small>実際は 0.0123</small></span><input type=number id=q step=any></label>
<label><span>地球-月距離 dist<small>ヒル半径の何倍 (0.5超は不安定)</small></span><input type=number id=dist step=any></label>
<label><span>地球質量/太陽質量 mE<small>実際は 3e-6</small></span><input type=text id=mE></label>
<label><span>シミュレーション年数 years</span><input type=number id=years step=any></label>
<label><span>積分の刻み dt</span><input type=text id=dt></label>
<h2>表示パラメタ</h2>
<label><span>左図の拡大率 zoom<small>空欄=自動</small></span><input type=text id=zoom placeholder="自動"></label>
<label><span>右図を地球固定系にする earth_fixed</span><input type=checkbox id=earth_fixed></label>
<label><span>軌跡の長さ [フレーム]</span><input type=number id=trail step=1></label>
<h2>時刻 (動画のどの瞬間か)</h2>
<input type=range id=frame_frac min=0 max=1 step=0.001>
<label><span id=tl>-</span></label>
<button id=play>▶ 再生</button>
<label><span>1コマの進み [フレーム]<small>大きいほど速く進む</small></span><input type=number id=pstep value=1 min=1 step=1></label>
<div id=pstat style="font-size:12px;color:#8fa0c8;margin-bottom:6px"></div>
<label><span>動画の長さ duration [秒]</span><input type=number id=duration step=1></label>
<label><span>fps</span><input type=number id=fps step=1></label>
<h2>画像サイズ</h2>
<label><span>幅 [inch]</span><input type=number id=width step=any></label>
<label><span>高さ [inch]</span><input type=number id=height step=any></label>
<label><span>dpi</span><input type=number id=dpi step=1></label>
<h2>色</h2>
<label>背景<input type=color id=bg></label><label>文字<input type=color id=fg></label>
<label>地球<input type=color id=cE></label><label>月<input type=color id=cM></label>
<label>太陽<input type=color id=cS></label><label>重心<input type=color id=cC></label>
<h2>標準値 (実際の値)</h2>
<table id=ref>
<tr><td>月/地球の質量比 q</td><td>0.0123</td></tr>
<tr><td>地球/太陽の質量比 mE</td><td>3.003e-6 <small>(sim.py は 3.0e-6)</small></td></tr>
<tr><td>地球の質量</td><td>5.972e24 kg</td></tr>
<tr><td>月の質量</td><td>7.342e22 kg</td></tr>
<tr><td>太陽の質量</td><td>1.989e30 kg</td></tr>
<tr><td>地球-月距離</td><td>384,400 km = 0.00257 AU</td></tr>
<tr><td>ヒル半径 (q=0.0123)</td><td>約 1.5×10⁶ km = 0.0100 AU</td></tr>
<tr><td>dist (距離/ヒル半径)</td><td>約 0.256</td></tr>
<tr><td>月の公転周期</td><td>27.32 日 (恒星月)</td></tr>
<tr><td>地球の公転周期</td><td>365.25 日 = 2π</td></tr>
<tr><td>単位系</td><td>GM<sub>太陽</sub>=1, 1AU=1, 時間1 ≈ 58.13 日</td></tr>
</table>
<button id=real>実際の値にする (q, mE, dist)</button>
<h2>操作</h2>
<button id=reset>既定値に戻す</button><button id=save>PNG を保存</button>
<button id=video>動画 (mp4) を書き出す</button><div id=vstat style="font-size:12px;color:#8fa0c8;margin-top:6px"></div>
<h2>sim.py で動画にするコマンド</h2><code id=cmd></code>
</div>
<div id="main"><img id=img><div id=status></div><div id=derived></div></div>
<script>
const D=__DEFAULTS__;
const ids=Object.keys(D);
const $=i=>document.getElementById(i);
function load(o){for(const k of ids){const e=$(k);if(e.type==='checkbox')e.checked=!!o[k];else e.value=o[k];}}
function params(){const u=new URLSearchParams();for(const k of ids){const e=$(k);u.set(k,e.type==='checkbox'?(e.checked?1:0):e.value);}return u;}
const saved=JSON.parse(localStorage.getItem('simgui')||'null');load(Object.assign({},D,saved||{}));
let timer=null,seq=0;
function schedule(){clearTimeout(timer);timer=setTimeout(draw,250);}
async function draw(){
  const my=++seq,u=params();localStorage.setItem('simgui',JSON.stringify(Object.fromEntries(u)));
  $('status').textContent='計算中…';
  const r=await fetch('/render?'+u);if(my!==seq)return;
  if(!r.ok){$('status').innerHTML='<span id=err>'+(await r.text())+'</span>';return;}
  const info=JSON.parse(r.headers.get('X-Info'));
  $('img').src=URL.createObjectURL(await r.blob());
  $('tl').textContent=`経過 ${info.days.toFixed(0)} 日 (フレーム ${info.frame}/${info.frames})`;
  $('status').textContent=`ヒル半径 ${info.rH.toExponential(3)} / 地球-月距離 ${info.d.toExponential(3)} / 拡大率 ${info.K.toFixed(1)} / 積分ステップ ${info.steps.toLocaleString()}`;
  $('derived').textContent=`この設定の実寸: 地球-月距離 ${Math.round(info.km).toLocaleString()} km / 月の公転周期 ${info.period.toFixed(2)} 日 / 月の質量 ${info.moon_kg.toExponential(3)} kg (地球 ${info.earth_kg.toExponential(3)} kg)`;
  let c='./venv/bin/python sim.py '+$('q').value;
  c+=` -d ${$('dist').value} --years ${$('years').value} --duration ${$('duration').value}`;
  if($('zoom').value.trim())c+=` -K ${$('zoom').value}`;
  if($('earth_fixed').checked)c+=' --earth-fixed';
  $('cmd').textContent=c+'\n(mE, dt, fps, 軌跡長, 色, 画像サイズ は sim.py の中の定数なので、変えたい場合は sim.py を編集)';
}
let playing=false,nfr=0,curfr=0;
function stopPlay(){playing=false;$('play').textContent='▶ 再生';$('pstat').textContent='';}
for(const k of ids)$(k).addEventListener('input',()=>{if(playing)stopPlay();schedule();});
$('play').onclick=async()=>{
  if(playing){stopPlay();return;}
  playing=true;$('play').textContent='⏸ 停止';
  clearTimeout(timer);++seq;
  const first=await fetch('/render?'+params());
  if(!first.ok){stopPlay();return;}
  const i0=JSON.parse(first.headers.get('X-Info'));nfr=i0.frames;
  let i=i0.frame>=nfr?0:i0.frame;
  let t0=performance.now(),n=0;
  while(playing){
    const u=params();u.set('frame_frac',(i/nfr).toFixed(6));
    const r=await fetch('/render?'+u);
    if(!playing)break;
    if(!r.ok){stopPlay();break;}
    const info=JSON.parse(r.headers.get('X-Info'));
    const old=$('img').src;$('img').src=URL.createObjectURL(await r.blob());if(old.startsWith('blob:'))URL.revokeObjectURL(old);
    $('frame_frac').value=i/nfr;
    $('tl').textContent=`経過 ${info.days.toFixed(0)} 日 (フレーム ${info.frame}/${info.frames})`;
    n++;const dt=(performance.now()-t0)/1000;
    if(dt>0.5){$('pstat').textContent=`再生中 約 ${(n/dt).toFixed(1)} コマ/秒`;if(dt>3){t0=performance.now();n=0;}}
    i+=Math.max(1,parseInt($('pstep').value)||1);
    if(i>nfr)i=0;
  }
};
$('real').onclick=()=>{$('q').value=0.0123;$('mE').value='3.003e-6';$('dist').value=0.256;draw();};
$('reset').onclick=()=>{load(D);draw();};
$('save').onclick=()=>{const a=document.createElement('a');a.href=$('img').src;a.download=`earth_moon_q${$('q').value}_t${$('frame_frac').value}.png`;a.click();};
$('video').onclick=async()=>{
  const r=await fetch('/video/start?'+params());
  if(!r.ok){$('vstat').textContent=await r.text();return;}
  $('video').disabled=true;
  const poll=async()=>{
    const j=await (await fetch('/video/status')).json();
    if(j.state==='running'){$('vstat').textContent=`書き出し中 ${j.done}/${j.total} フレーム`;setTimeout(poll,700);}
    else{$('video').disabled=false;$('vstat').textContent=j.state==='done'?'保存しました: '+j.path:'失敗: '+j.msg;}
  };poll();
};
draw();
</script></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, body, ctype, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            page = PAGE.replace("__DEFAULTS__", json.dumps(DEFAULTS))
            return self.reply(200, page.encode(), "text/html; charset=utf-8")
        if u.path == "/render":
            try:
                p = parse(parse_qs(u.query))
                with _lock:
                    png, info = render(p)
                return self.reply(200, png, "image/png", {"X-Info": json.dumps(info)})
            except ValueError as e:
                return self.reply(400, str(e).encode(), "text/plain; charset=utf-8")
        if u.path == "/video/start":
            try:
                p = parse(parse_qs(u.query))
                if not shutil.which("ffmpeg"):
                    raise ValueError("ffmpeg が見つかりません")
                with _vlock:
                    if JOB["state"] == "running":
                        raise ValueError("別の動画を書き出し中です")
                    simulate(p)          # 範囲外などのエラーをここで返す
                    out = video_name(p)
                    JOB.update(state="running", done=0, total=1, out=out, msg="")
                    threading.Thread(target=make_video, args=(p, out), daemon=True).start()
                return self.reply(200, b"{}", "application/json")
            except ValueError as e:
                return self.reply(400, str(e).encode(), "text/plain; charset=utf-8")
        if u.path == "/video/status":
            return self.reply(200, json.dumps(dict(JOB, path=os.path.abspath(JOB["out"]) if JOB["out"] else "")).encode(), "application/json")
        self.reply(404, b"not found", "text/plain")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0, help="0 なら空きポートを自動選択")
    ap.add_argument("--browser", action="store_true", help="アプリ窓でなく既定ブラウザで開く")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        if a.browser or a.no_open:
            raise ImportError
        import webview  # pywebview: OS 標準の WebView を使う (Qt 不要)
        webview.create_window("3体問題 シミュレータ", url, width=1280, height=860)
        webview.start()  # 窓を閉じるまでここで待つ
    except ImportError:
        print("GUI:", url, " (終了は Ctrl-C)")
        if not a.no_open:
            webbrowser.open(url)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
    srv.shutdown()
