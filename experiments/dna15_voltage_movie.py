import json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import banana_guard

TH, REST, DT, FPS, HOLD = -45.0, -52.0, 0.01, 25, 25
W, H, TMAX, NB = 1440, 880, 2.0, 200
CONDS, SIDES = ("baseline", "block"), ("left", "right")
VCOL, ECOL, ICOL = ((30, 80, 200), (200, 60, 20)), (200, 70, 40), (40, 80, 190)
try:
    F10, F12, F14, F18 = (ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", z) for z in (10, 12, 14, 18))
except OSError:
    F10, F12, F14, F18 = (ImageFont.load_default(z) for z in (10, 12, 14, 18))


import numpy as np

def spike_times(frames, k):
    times = [f["t"] for f in frames]
    counts = [int(f["counts"][k]) for f in frames]
    return np.repeat(times, counts)
def draw_bananas(d, fx, fy, poly, dy):
    for offset in (-0.10, 0.10):
        color = "orange" if offset == dy else "gray"
        pts = [(fx(x), fy(y + offset)) for x, y in poly]
        d.line(pts, fill=color, width=2)
def load(c, s):
    stem = ROOT / "reports" / f"dna15-{c}-{s}"
    z = np.load(str(stem) + ".npz")
    js = json.loads(Path(str(stem) + ".json").read_text())
    fr = js["frames"] if isinstance(js, dict) and "frames" in js else js
    xy = [(f["xyz"][0], f["xyz"][1]) if isinstance(f, dict) else f[:2] for f in fr]
    return z["t_s"], z["v_mv"], z["e_mv"], z["i_mv"], np.asarray(xy, float), fr


P = {}
for c in CONDS:
    for s in SIDES:
        t, v, e, i, xy, frames = load(c, s)
        b = np.arange(len(t)) // 100
        mn, mx = np.full((NB, 2), 1e9), np.full((NB, 2), -1e9)
        np.minimum.at(mn, b, v); np.maximum.at(mx, b, v)
        last = np.zeros((NB, 2)); last[b] = v
        P[c, s] = (t, v, xy, mn, mx, last, [spike_times(frames, k) for k in (0, 1)],
                   [np.bincount(b, e[:, k], NB) for k in (0, 1)], [np.bincount(b, i[:, k], NB) for k in (0, 1)])

V = np.concatenate([p[1].ravel() for p in P.values()])
VLO, VHI = min(V.min(), REST) - 2.0, max(V.max(), TH) + 2.0
IMAX = max(np.abs(np.array([p[7][k] for p in P.values() for k in (0, 1)])).max(),
           np.abs(np.array([p[8][k] for p in P.values() for k in (0, 1)])).max()) or 1.0
B = np.asarray(banana_guard._banana_pts(), float)[:, :2]
BAN = [B] if B.ndim == 2 else list(B)
A = np.vstack([p[2] for p in P.values()] + [q + (0.0, d) for q in BAN for d in (-0.10, 0.10)])
pad = 0.04 * max(np.ptp(A[:, 0]), np.ptp(A[:, 1]))
EX = (A[:, 0].min() - pad, A[:, 0].max() + pad, A[:, 1].min() - pad, A[:, 1].max() + pad)


def mapper(box):
    bx, by, bw, bh = box
    x0, x1, y0, y1 = EX
    sc = min(bw / (x1 - x0), bh / (y1 - y0))
    ox, oy = bx + (bw - sc * (x1 - x0)) / 2, by + (bh - sc * (y1 - y0)) / 2
    return (lambda x: ox + (x - x0) * sc), (lambda y: oy + (y1 - y) * sc)


def draw_frame(tc):
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    d.text((12, 6), "DNa15 | voltage: blue = left, red = right | synaptic input / 10 ms: red = excitation, blue = inhibition | orange = odor source | robot arm off", font=F14, fill="black")
    d.text((W - 152, 4), f"t = {tc:5.2f} s", font=F18, fill="black")
    for ci, s in enumerate(SIDES):
        d.text((368 + ci * 712, 26), s.upper() + " ODOR", font=F12, fill=(70, 70, 70), anchor="ma")
    for ri, c in enumerate(CONDS):
        for ci, s in enumerate(SIDES):
            cy, cx = 46 + ri * 414, 8 + ci * 712
            gx, gw = cx + 60, 632
            t, v, xy, mn, mx, last, spk, eb, ib = P[c, s]
            dy = -0.10 if s == "left" else 0.10
            tv = (cx + 12, cy + 22, 330, 212); fx, fy = mapper(tv)
            d.rectangle([tv[0], tv[1], tv[0] + tv[2], tv[1] + tv[3]], outline=(215, 215, 215))
            d.text((cx + 12, cy + 2), f"{c} / {s}", font=F14, fill="black")
            for poly in BAN: draw_bananas(d, fx, fy, poly, dy)
            path = [(fx(x), fy(y)) for x, y in xy[:int(round(tc / TMAX * (len(xy) - 1))) + 1]]
            if len(path) > 1: d.line(path, fill=(25, 25, 25), width=2)
            d.ellipse([path[-1][0] - 4, path[-1][1] - 4, path[-1][0] + 4, path[-1][1] + 4], fill=(210, 30, 30))
            d.text((cx + 352, cy + 24), f"spikes L {np.count_nonzero(spk[0] <= tc)}  R {np.count_nonzero(spk[1] <= tc)}", font=F14, fill="black")
            my0, mh = cy + 240, 58
            X = lambda tt: gx + gw * min(tt, TMAX) / TMAX
            Y = lambda vv: my0 + mh * (VHI - vv) / (VHI - VLO)
            d.rectangle([gx, my0, gx + gw, my0 + mh], outline=(205, 205, 205))
            [d.line([(gx + q, Y(TH)), (gx + q + 5, Y(TH))], fill=(140, 140, 140)) for q in range(0, gw, 9)]
            d.line([(gx, Y(REST)), (gx + gw, Y(REST))], fill=(175, 175, 215))
            d.text((cx + 12, Y(TH) - 6), "-45", font=F10, fill=(90, 90, 90))
            d.text((cx + 12, Y(REST) - 6), "-52", font=F10, fill=(120, 120, 175))
            bn, st = min(NB, int(tc / DT + 1e-9)), gw / NB
            for k in (0, 1):
                [d.line([(gx + (b + 0.5) * st, Y(mn[b, k])), (gx + (b + 0.5) * st, Y(mx[b, k]))], fill=VCOL[k]) for b in range(bn)]
                m1 = int(np.searchsorted(t, tc, "right"))
                seg = [(X(t[j]), Y(v[j, k])) for j in range(min(int(np.searchsorted(t, bn * DT)), m1), m1)]
                if bn: seg.insert(0, (gx + (bn - 0.5) * st, Y(last[bn - 1, k])))
                if len(seg) > 1: d.line(seg, fill=VCOL[k])
            for r, (nm, k) in enumerate((("LEFT DN", 0), ("RIGHT DN", 1))):
                iy, ih = cy + 310 + r * 42, 38
                mid = iy + ih / 2
                d.rectangle([gx, iy, gx + gw, iy + ih], outline=(215, 215, 215))
                d.line([(gx, mid), (gx + gw, mid)], fill=(150, 150, 150))
                d.text((cx + 12, iy + 13), nm, font=F10, fill="black")
                for b in range(bn):
                    for val, cl in ((eb[k][b], ECOL), (ib[k][b], ICOL)):
                        d.line([(gx + (b + 0.5) * st, mid), (gx + (b + 0.5) * st, mid - (ih / 2 - 1) * val / IMAX)], fill=cl, width=2)
            d.text((gx, cy + 394), "0", font=F10, fill=(90, 90, 90))
            d.text((gx + gw - 16, cy + 394), "2 s", font=F10, fill=(90, 90, 90))
    return im


proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                         "yuv420p", "-crf", "18", str(ROOT / "reports" / "dna15-voltage.mp4")], stdin=subprocess.PIPE)
nf, buf = int(round(TMAX / DT)), None
for k in range(nf + HOLD):
    buf = draw_frame(min(k, nf) * DT).tobytes()
    proc.stdin.write(buf)
proc.stdin.close(); sys.exit(proc.wait())
