from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "banana-choice.png"
RADIUS = 0.0085
THRESHOLD = 0.020


def font(size):
    for path in ("C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/gulim.ttc"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render(prefix="banana-choice", out=OUT):
    names = ("left", "right", "blank")
    data = [json.loads((ROOT / "reports" / f"{prefix}-{n}.json").read_text(encoding="utf-8")) for n in names]
    base = np.asarray(data[0]["frames"][0]["xyz"], float)
    fruits = [np.array([[x, y + off, z] for x, y, z in __import__("banana_guard")._banana_pts()])
              for off in (-0.10, 0.10)]
    tracks = [np.asarray([f["xyz"] for f in d["frames"]], float) for d in data]
    allpts = np.vstack([base[None, :], *fruits, *tracks])
    # Start is at +X with heading toward -X; negative world Y is fly-relative left.
    xmin, xmax = allpts[:, 0].min() - .04, allpts[:, 0].max() + .04
    ymin, ymax = allpts[:, 1].min() - .05, allpts[:, 1].max() + .05
    W, H, margin, gap = 1500, 740, 75, 24
    pw = (W - 2 * margin - 2 * gap) // 3
    ph = H - 240
    scale = min((pw - 30) / (xmax - xmin), (ph - 45) / (ymax - ymin))
    im = Image.new("RGB", (W, H), "#f7f8fa")
    dr = ImageDraw.Draw(im)
    titles = ("왼쪽 향", "오른쪽 향", "양쪽 향 없음")
    for idx, (name, d, track) in enumerate(zip(names, data, tracks)):
        x0 = margin + idx * (pw + gap)
        dr.rounded_rectangle((x0, 18, x0 + pw, H - 16), radius=14, fill="white", outline="#d7dce2", width=2)
        dr.text((x0 + 18, 28), titles[idx], font=font(25), fill="#17212b")
        dr.text((x0 + 18, 60), "초기 진행 방향 ←  ·  아래쪽 = 초파리 기준 왼쪽", font=font(12), fill="#59636e")
        ax, ay = x0 + 20, 82
        def xy(p):
            return (ax + (p[0] - xmin) * scale, ay + (ymax - p[1]) * scale)
        for j, pts in enumerate(fruits):
            active = (name == "left" and j == 0) or (name == "right" and j == 1)
            color = "#f2a900" if active else "#aab2bd"
            pts2 = [xy(p) for p in pts]
            # Continuous 2 cm surface zone: capsule segments with round caps.
            zone_r = (THRESHOLD + RADIUS + .0015) * scale
            dr.line(pts2, fill="#dff3f8", width=max(1, int(2 * zone_r)), joint="curve")
            for px, py in pts2:
                dr.ellipse((px-zone_r, py-zone_r, px+zone_r, py+zone_r), fill="#dff3f8")
            dr.line(pts2, fill=color, width=max(5, int(2 * RADIUS * scale)), joint="curve")
            for px, py in pts2:
                rr = RADIUS * scale
                dr.ellipse((px-rr, py-rr, px+rr, py+rr), fill=color)
        path = [xy(p) for p in track]
        if len(path) > 1:
            dr.line(path, fill="#00a6c7", width=4, joint="curve")
        sx, sy = path[0]
        if name == "blank":
            dr.ellipse((sx-9, sy-9, sx+9, sy+9), outline="#1261a0", width=3)
        else:
            dr.ellipse((sx-7, sy-7, sx+7, sy+7), fill="#1261a0", outline="white", width=2)
        ex, ey = path[-1]
        dot = 4 if name == "blank" else 7
        dr.ellipse((ex-dot, ey-dot, ex+dot, ey+dot), fill="#d1495b", outline="white", width=2)
        result = d.get("result", {})
        choice = result.get("choice")
        choice_ko = {"left":"왼쪽", "right":"오른쪽", "tie":"동시", "no_entry":"진입 없음"}.get(choice, "결과 미기록")
        t = result.get("entry_time")
        detail = f"선택: {choice_ko}" + (f"  ·  {t:.3f} s" if isinstance(t, (int,float)) else "")
        gaps = result.get("minimum_gap_m", {})
        if gaps:
            gap_text = "최소 표면 간격 " + " / ".join(f"{ {'left':'왼쪽','right':'오른쪽'}.get(side, side) } {value*100:.1f} cm" for side, value in gaps.items())
        else:
            gap_text = "최소 표면 간격: 결과에 없음"
        dr.text((x0 + 18, H-111), detail, font=font(17), fill="#26323d")
        dr.text((x0 + 18, H-84), gap_text, font=font(13), fill="#59636e")
        marker_text = "시작 ○  끝 •" if name == "blank" else "시작 •  끝 •"
        dr.text((x0 + 18, H-57), marker_text + "  청록 궤적: 실제 단일 seed", font=font(13), fill="#59636e")
        dr.text((x0 + 18, H-34), "주황: 냄새원  회색: 비활성 과일", font=font(13), fill="#59636e")
        bar = .02 * scale
        by = H - 135
        dr.line((x0 + 22, by, x0 + 22 + bar, by), fill="#26323d", width=4)
        dr.line((x0 + 22, by-5, x0 + 22, by+5), fill="#26323d", width=2)
        dr.line((x0 + 22 + bar, by-5, x0 + 22 + bar, by+5), fill="#26323d", width=2)
        dr.text((x0 + 27 + bar, by-10), "2 cm", font=font(12), fill="#26323d")
    out = Path(out)
    im.save(out)
    return out


if __name__ == "__main__":
    print(render())
