import json, subprocess, shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import banana_guard as g

root = Path(__file__).resolve().parents[1]
W, H, FPS, N = 1440, 820, 25, 201
F = {s: ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", s) for s in (12, 15, 20)}
FB = {s: ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", s) for s in (15, 20)}
scents, modes = ("left", "right"), ("normal", "swap", "equal")
frames = {}
for s in scents:
    for m in modes:
        v = json.loads((root / "reports" / f"banana-dn-{s}-{m}.json").read_text())["frames"]
        assert len(v) == N
        frames[s, m] = v
pts = np.asarray(g._banana_pts(), float)
fruit = {"left": pts + [0.0, -0.1, 0.0], "right": pts + [0.0, 0.1, 0.0]}
track = {k: np.array([q["xyz"] for q in v], float) for k, v in frames.items()}
allp = np.vstack([fruit["left"][:, :2], fruit["right"][:, :2]] + [t[:, :2] for t in track.values()])
lo, hi = allp.min(0) - 0.04, allp.max(0) + 0.04
xmin, ymin = lo
xmax, ymax = hi
cw, chh = (W - 4 * 12) / 3, (H - 46 - 3 * 12) / 2
rows = (("DNa15 L", (120, 220, 140)), ("DNa15 R", (90, 170, 255)),
        ("DNb01 L", (240, 130, 210)), ("DNb01 R", (235, 205, 90)))
out = root / "reports" / "banana-dn-comparison.mp4"
exe = shutil.which("ffmpeg")
assert exe
enc = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast",
                        "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
for k in range(250):
    i = min(k, N - 1)
    im = Image.new("RGB", (W, H), (14, 16, 22))
    d = ImageDraw.Draw(im)
    d.text((16, 8), "향에 대한 하행뉴런 조향 실험 · 로봇팔 꺼짐", font=FB[20], fill=(238, 242, 255))
    d.text((16, 30), "주황 = 냄새원   회색 = 무향 과일   청록 = 실제 비행 궤적   노랑 = 몸의 방향   눈금 = 발화가 발생한 10ms 구간",
           font=F[12], fill=(150, 160, 185))
    d.text((W - 310, 13), f"t = {i * 0.01:.2f} s   playback 0.25x", font=F[15], fill=(180, 190, 215))
    for r, scent in enumerate(scents):
        for c, mode in enumerate(modes):
            v, tr = frames[scent, mode], track[scent, mode]
            raws = np.array([q["counts"] for q in v], float)
            pns = np.array([q["pn"] for q in v], float)
            x0, y0 = 12 + c * (cw + 12), 46 + r * (chh + 12)
            bx0, by0, bx1, by1 = x0 + 6, y0 + 22, x0 + cw - 6, y0 + 208
            sc = min((bx1 - bx0) / (xmax - xmin), (by1 - by0) / (ymax - ymin))
            cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
            mx, my = (xmin + xmax) / 2, (ymin + ymax) / 2
            d.rectangle([bx0, by0, bx1, by1], outline=(52, 58, 76))
            d.text((x0 + 6, y0 + 2), f"향 {scent}  ·  출력 {mode}", font=FB[15], fill=(235, 240, 255))
            for name, arr in (("left", fruit["left"]), ("right", fruit["right"])):
                d.line([(cx + (p[0] - mx) * sc, cy - (p[1] - my) * sc) for p in arr],
                       fill=(255, 150, 0) if name == scent else (108, 114, 138), width=4 if name == scent else 3)
            d.line([(cx + (p[0] - mx) * sc, cy - (p[1] - my) * sc) for p in tr[:i + 1]],
                   fill=(0, 210, 255), width=4, joint="curve")
            gx, gy = cx + (tr[i][0] - mx) * sc, cy - (tr[i][1] - my) * sc
            d.ellipse([gx - 5, gy - 5, gx + 5, gy + 5], fill=(255, 60, 60))
            yaw = v[i]["yaw"]
            d.line([(gx, gy), (gx + 26 * np.cos(yaw), gy - 26 * np.sin(yaw))], fill=(255, 240, 90), width=3)
            sxa, sxb, sy = x0 + 76, x0 + cw - 8, y0 + 224
            for j, (name, col) in enumerate(rows):
                ry = sy + j * 21
                d.text((x0 + 6, ry + 3), name, font=F[12], fill=col)
                d.line([(sxa, ry + 17), (sxb, ry + 17)], fill=(64, 70, 90), width=1)
                for q in np.nonzero(raws[:i + 1, j])[0]:
                    tx = sxa + (sxb - sxa) * q / (N - 1)
                    d.line([(tx, ry + 3), (tx, ry + 16)], fill=col, width=2)
            rt, pt = raws[:i + 1].sum(0), pns[:i + 1].sum(0)
            d.text((x0 + 6, sy + 88), f"raw DNa15 {rt[0]:.0f}/{rt[1]:.0f}  DNb01 {rt[2]:.0f}/{rt[3]:.0f}",
                   font=F[12], fill=(200, 208, 228))
            d.text((x0 + 6, sy + 104),
                   f"PN L {pt[0]:.1f}  R {pt[1]:.1f}   cmd {v[i]['cmd']:+.2f}   yaw {np.degrees(yaw):+.0f} deg",
                   font=F[12], fill=(200, 208, 228))
    enc.stdin.write(np.asarray(im).tobytes())
enc.stdin.close()
assert enc.wait() == 0
