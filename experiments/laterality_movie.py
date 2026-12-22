"""Render paired laterality histories after the eight trials have been run.

Usage: .flybody-policy-env\\Scripts\\python.exe experiments/laterality_movie.py
Requires reports/lateral-{dm1,cider}-{baseline,block}-s19-{left,right}.json.
"""
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import banana_guard
from banana_choice_gap import signed_surface_gap

W, H, FPS = 1920, 1080, 25
BG, FG, DIM, GRID = (18, 21, 27), (236, 239, 244), (145, 151, 164), (54, 60, 72)
COLORS = {"left": (255, 111, 105), "right": (91, 178, 255), "trail": (96, 225, 222),
          "gap": (255, 191, 83), "wrong": (242, 93, 190), "yaw": (170, 142, 255)}
FONT_PATH = r"C:\Windows\Fonts\malgun.ttf"
FONT_BOLD = r"C:\Windows\Fonts\malgunbd.ttf"


def font(size, bold=False):
    for p in ([FONT_BOLD, FONT_PATH] if bold else [FONT_PATH]):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


F_TITLE, F_HEAD, F_BODY, F_SMALL = (font(s, b) for s, b in ((30, True), (21, True), (17, False), (14, False)))


class PoseInset:
    """Small lazy MuJoCo render of the saved Flybody pose, cached per record frame."""
    def __init__(self):
        import mujoco
        self.mj = mujoco
        xml = ROOT / "reports" / "flybody-main" / "flybody" / "fruitfly" / "assets" / "fruitfly.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.width, self.height = 124, 92
        self.renderer = None
        self.thorax = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.cam)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = .65, 120., -25.
        self.cache_key, self.cache_image = None, None

    def get(self, key, qpos):
        if self.cache_key == key:
            return self.cache_image
        if self.renderer is None:
            self.model.vis.global_.offwidth = max(int(self.model.vis.global_.offwidth), self.width)
            self.model.vis.global_.offheight = max(int(self.model.vis.global_.offheight), self.height)
            self.renderer = self.mj.Renderer(self.model, height=self.height, width=self.width)
        assert len(qpos) == self.model.nq, "saved qpos must match Flybody fruitfly.xml"
        self.data.qpos[:] = qpos
        self.mj.mj_forward(self.model, self.data)
        self.cam.lookat[:] = self.data.xpos[self.thorax]
        self.renderer.update_scene(self.data, camera=self.cam)
        self.cache_image = Image.fromarray(self.renderer.render()).copy()
        self.cache_key = key
        return self.cache_image

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def load():
    runs = {}
    RUN_META.clear()
    for profile in ("dm1", "cider"):
        for mode in ("baseline", "block"):
            for side in ("left", "right"):
                name = f"lateral-{profile}-{mode}-s19-{side}.json"
                path = ROOT / "reports" / name
                if not path.exists():
                    raise FileNotFoundError(f"Missing {path}; run all eight simulations first.")
                raw = json.loads(path.read_text(encoding="utf-8"))
                frames = raw.get("frames", raw if isinstance(raw, list) else None)
                if not frames:
                    raise ValueError(f"No frames in {path}")
                # Compute signed gaps and 2 ms entry candidates once per run.
                series(frames)
                runs[(profile, mode, side)] = frames
                RUN_META[(profile, mode, side)] = raw.get("n_cells", {})
    return runs


PTS = np.asarray(banana_guard._banana_pts(), float)[:, :2]
FRUIT = {"left": PTS + [0.0, -0.10], "right": PTS + [0.0, 0.10]}


def field(frame, *keys, default=None):
    for key in keys:
        if key in frame:
            return frame[key]
    return default


BANANA_3D = np.round(np.asarray(banana_guard._banana_pts(), float), 6)
FRUIT_3D = {"left": BANANA_3D + [0., -.10, 0.], "right": BANANA_3D + [0., .10, 0.]}


def interpolated_points(frames):
    xyz = np.asarray([f["xyz"] for f in frames], float)
    points = np.concatenate([xyz[i] + (xyz[i + 1] - xyz[i]) * np.arange(5)[:, None] / 5
                             for i in range(len(xyz) - 1)] + [xyz[-1:]], axis=0)
    times = np.arange(len(points)) * .002
    return points, times


def series(frames):
    cached = SERIES_CACHE.get(id(frames))
    if cached is not None:
        return cached
    t = np.asarray([float(field(f, "t", "time", default=i * .01)) for i, f in enumerate(frames)])
    xyz = np.asarray([f["xyz"] for f in frames], float)
    xy = xyz[:, :2]
    yaw = np.asarray([float(field(f, "yaw", default=0)) for f in frames])
    act = [f["activity"] for f in frames]
    orn = np.asarray([a["ORN_DM1"] for a in act], dtype=float)
    pn = np.asarray([a["DM1_lPN"] for a in act], dtype=float)
    dn = np.asarray([a["DNa15"] for a in act], dtype=float)
    # The trial writes these duplicated readouts from the same monitor bins.
    assert np.array_equal(pn, np.asarray([f["pn"] for f in frames], dtype=float)), "DM1_lPN must equal recorded pn"
    assert np.array_equal(dn, np.asarray([f["counts"][:2] for f in frames], dtype=float)), "DNa15 must equal counts[:2]"
    recorded_orn = np.asarray([f["orn"] for f in frames], dtype=float)
    cider_names = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
    is_cider = all(all(name in f["activity"] for name in cider_names) for f in frames)
    if is_cider:
        orn_total = np.asarray([[f["activity"][name] for name in cider_names]
                                for f in frames], dtype=float).sum(axis=1)
        assert np.array_equal(orn_total, recorded_orn), "six cider ORN channels must equal recorded orn"
    else:
        assert np.array_equal(orn, recorded_orn), "DM1 ORN must equal recorded orn"
    points, pt = interpolated_points(frames)
    gaps = {s: np.asarray([signed_surface_gap(p, FRUIT_3D[s]) for p in points]) for s in ("left", "right")}
    # Sampled frame values are retained for the live plots; the interpolated
    # series is authoritative for the entry classification.
    sampled_gaps = {side: np.asarray([signed_surface_gap(p, FRUIT_3D[side]) for p in xyz])
                    for side in FRUIT_3D}
    sampled_gap = np.minimum(sampled_gaps["left"], sampled_gaps["right"])
    result = {"t": t, "xy": xy, "xyz": xyz, "yaw": np.unwrap(yaw), "gap": sampled_gap,
              "sampled_gaps": sampled_gaps, "entry_gaps": gaps, "entry_times": pt,
              "orn": orn, "pn": pn, "dn": dn}
    SERIES_CACHE[id(frames)] = result
    return result


def frame_for(frames, time):
    t = np.asarray([float(field(f, "t", "time", default=i * .01)) for i, f in enumerate(frames)])
    return min(len(frames) - 1, int(np.searchsorted(t, time, side="right") - 1))


def entrance(s, side, max_time):
    threshold = .020
    valid = s["entry_times"] <= max_time + 1e-9
    entries = {k: (float(s["entry_times"][np.flatnonzero((v <= threshold) & valid)[0]])
                   if np.any((v <= threshold) & valid) else None) for k, v in s["entry_gaps"].items()}
    if entries["left"] is None and entries["right"] is None:
        return None, None
    winner = "left" if entries["right"] is None or (entries["left"] is not None and entries["left"] < entries["right"]) else "right"
    if entries["left"] is not None and entries["left"] == entries["right"]:
        return entries[side], None
    return entries[winner], winner == side


SERIES_CACHE = {}
RUN_META = {}


def plot_track(draw, box, t, vals, color, *, signed=False, ymax=None, xmax=2.0):
    x0, y0, x1, y1 = box
    draw.rectangle(box, outline=GRID)
    if len(t) < 2:
        return
    hi = max(1e-9, float(ymax or np.nanmax(np.abs(vals)) or 1))
    vals = np.clip(np.asarray(vals, float), -hi if signed else 0, hi)
    def xy(i):
        x = x0 + np.clip(t[i] / max(1e-9, xmax), 0, 1) * (x1 - x0)
        y = y0 + (y1 - y0) * (0.5 - 0.48 * vals[i] / hi) if signed else y1 - (y1-y0) * np.clip(vals[i]/hi, 0, 1)
        return x, y
    if signed:
        yzero = (y0 + y1) / 2
        draw.line((x0, yzero, x1, yzero), fill=GRID)
    pts = [xy(i) for i in range(len(t))]
    draw.line(pts, fill=color, width=3)


def render(runs, time, chapter, inset):
    profile = "dm1" if chapter == 0 else "cider"
    layer_traces = {}
    layer_scales = {"ORN_DM1": 1e-9, "DM1_lPN": 1e-9, "DNa15": 1e-9}
    for key, frames in runs.items():
        if key[0] != profile:
            continue
        data = series(frames)
        cells = RUN_META.get(key, {})
        orn_cells = cells.get("ORN_DM1", [35, 33])
        traces = {
            "ORN_DM1": np.cumsum(data["orn"], axis=0)[:, 0] / max(1, orn_cells[0]) - np.cumsum(data["orn"], axis=0)[:, 1] / max(1, orn_cells[1]),
            "DM1_lPN": np.cumsum(data["pn"], axis=0)[:, 0] - np.cumsum(data["pn"], axis=0)[:, 1],
            "DNa15": np.cumsum(data["dn"], axis=0)[:, 0] - np.cumsum(data["dn"], axis=0)[:, 1],
        }
        layer_traces[key] = traces
        for name, vals in traces.items():
            layer_scales[name] = max(layer_scales[name], float(np.max(np.abs(vals))))
    fig = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(fig)
    label = "1장  DM1 냄새 경로" if chapter == 0 else "2장  사과식초 6채널 대리 입력"
    d.text((36, 20), label, font=F_TITLE, fill=FG)
    d.text((W-36, 29), "각 패널: 같은 시간 · 재생속도 0.25× · 좌우 표적 Y = ±0.10 m", font=F_BODY, fill=DIM, anchor="ra")
    panel_w, panel_h, x0, y0, gap = 912, 488, 32, 78, 24
    for side_i, side in enumerate(("left", "right")):
        for mode_i, mode in enumerate(("baseline", "block")):
            x, y = x0 + mode_i * (panel_w + gap), y0 + side_i * (panel_h + 18)
            frames = runs[(profile, mode, side)]
            s = series(frames)
            j = frame_for(frames, time)
            now = s["t"][j]
            d.rounded_rectangle((x, y, x+panel_w, y+panel_h), radius=12, outline=GRID, width=2)
            d.text((x+16, y+10), f"표적 {side.upper()}  |  {mode.upper()}", font=F_HEAD, fill=COLORS[side])
            mode_label = "원래 연결" if mode == "baseline" else "DNa15 억제 제거"
            d.text((x+panel_w-16, y+14), f"{mode_label} · t = {now:.2f} s", font=F_BODY, fill=FG, anchor="ra")
            # XY occupies the left half; both target geometries and full path remain visible.
            bx, by, bw, bh = x+14, y+48, 430, 278
            allp = np.vstack((s["xy"], FRUIT["left"], FRUIT["right"]))
            lo, hi = allp.min(0)-.025, allp.max(0)+.025
            scale = min((bw-20)/(hi[0]-lo[0]), (bh-20)/(hi[1]-lo[1]))
            cx, cy = (lo+hi)/2
            def xy(p): return (bx+bw/2+(p[0]-cx)*scale, by+bh/2-(p[1]-cy)*scale)
            d.rectangle((bx, by, bx+bw, by+bh), outline=GRID)
            for fruit_side, col in (("left", COLORS["left"]), ("right", COLORS["right"])):
                pts = [xy(p) for p in FRUIT[fruit_side]]
                d.line(pts, fill=col, width=7 if fruit_side == side else 4)
                d.text((pts[-1][0]+5, pts[-1][1]-8), f"{fruit_side} banana", font=F_SMALL, fill=col)
            d.line([xy(p) for p in s["xy"]], fill=(75, 82, 96), width=2)
            d.line([xy(p) for p in s["xy"][:j+1]], fill=COLORS["trail"], width=4)
            d.text((bx+8, by+8), "회색: 전체 궤적 · 청록: 현재까지", font=F_SMALL, fill=FG)
            px, py = xy(s["xy"][j]); yaw = s["yaw"][j]
            d.ellipse((px-6, py-6, px+6, py+6), fill=FG)
            d.line((px, py, px+24*math.cos(yaw), py-24*math.sin(yaw)), fill=COLORS["yaw"], width=3)
            pose = inset.get((profile, mode, side, j), frames[j]["qpos"])
            fig.paste(pose, (bx+bw-pose.width-5, by+bh-pose.height-5))
            d.text((bx, by+bh+3), f"XY (m)   yaw {math.degrees(yaw):+.1f}°", font=F_SMALL, fill=DIM)
            # Compact signal plots share time axis and retain cumulative totals.
            tx0, tx1 = x+466, x+panel_w-16
            gap_values = s["sampled_gaps"][side]
            traces = layer_traces[(profile, mode, side)]
            subseries = ((f"표적 {side.upper()} signed gap {gap_values[j]:+.3f} m", gap_values, COLORS["gap"], True, .08),
                         ("ORN_DM1 누적 L-R / 세포", traces["ORN_DM1"], COLORS["left"], True, layer_scales["ORN_DM1"]),
                         ("DM1_lPN 누적 L-R (spikes)", traces["DM1_lPN"], COLORS["yaw"], True, layer_scales["DM1_lPN"]),
                         ("DNa15 누적 L-R (spikes)", traces["DNa15"], COLORS["right"], True, layer_scales["DNa15"]))
            for r, (title, values, col, signed, scale_y) in enumerate(subseries):
                sy = y+48+r*65
                d.text((tx0, sy), title, font=F_SMALL, fill=FG)
                vals = np.asarray(values[:j+1], float)
                plot_track(d, (tx0, sy+19, tx1, sy+55), s["t"][:j+1], vals, col,
                           signed=signed, ymax=scale_y, xmax=2.0)
                if r > 0:
                    totals = np.cumsum({"ORN_DM1": s["orn"], "DM1_lPN": s["pn"], "DNa15": s["dn"]}["ORN_DM1" if r == 1 else "DM1_lPN" if r == 2 else "DNa15"], axis=0)[j]
                    if r == 1:
                        cells = RUN_META.get((profile, mode, side), {}).get("ORN_DM1", [35, 33])
                        total_text = f"raw L {totals[0]:.0f}/{cells[0]}  R {totals[1]:.0f}/{cells[1]}"
                    else:
                        total_text = f"raw L {totals[0]:.0f}  R {totals[1]:.0f}"
                    d.text((tx1, sy), total_text, font=F_SMALL, fill=DIM, anchor="ra")
            et, correct = entrance(s, side, now)
            if et is None:
                verdict = "현재까지 2 cm 진입 없음"
                vc = DIM
            elif correct is True:
                verdict, vc = f"{et:.2f}s: 표적 쪽 진입", COLORS[side]
            elif correct is False:
                verdict, vc = f"{et:.2f}s: 반대쪽 진입", COLORS["wrong"]
            else:
                verdict, vc = f"{et:.2f}s: 진입 기록 (쪽 미기록)", COLORS["gap"]
            d.text((x+16, y+panel_h-31), verdict, font=F_BODY, fill=vc)
            d.text((x+panel_w-16, y+panel_h-31),
                   f"yaw {math.degrees(s['yaw'][j]):+.1f}°",
                   font=F_SMALL, fill=FG, anchor="ra")
    d.text((36, H-28), f"실제 기록 프레임을 나란히 비교 · 챕터 {chapter+1}/2", font=F_SMALL, fill=DIM)
    return fig


def main():
    runs = load()
    duration = max(float(field(fr, "t", "time", default=i*.01))
                   for fs in runs.values() for i, fr in enumerate(fs))
    out = ROOT / "reports" / "laterality-comparison.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt",
           "yuv420p", "-crf", "19", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    inset = PoseInset()
    try:
        for ch, profile in enumerate(("dm1", "cider")):
            end = max(float(field(f, "t", "time", default=i*.01)) for (p, _, _), fs in runs.items() if p == profile for i, f in enumerate(fs))
            # At 25 output fps, advance the simulation by 10 ms per video frame:
            # 0.25x playback relative to wall-clock video time.
            times = np.linspace(0, end, max(2, int(round(end*FPS/0.25))+1))
            for t in np.concatenate((times, np.repeat(end, FPS))):
                proc.stdin.write(render(runs, float(t), ch, inset).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg encoding failed")
    finally:
        inset.close()
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        if proc.poll() is None:
            proc.kill()


if __name__ == "__main__":
    main()
