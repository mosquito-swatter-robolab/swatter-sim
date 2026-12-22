from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import banana_guard as guard

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "banana-choice-orn-s7.mp4"
W, H, FPS = 1280, 760, 25
TITLE_H, VIEW_H, PANEL_W = 42, 460, W // 2
FONT = r"C:\Windows\Fonts\malgun.ttf"


def font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def wrapper_fly_xml():
    # Match Fly._build_renderer's exact package and asset search order.
    import flybody

    base = Path(os.path.dirname(os.path.abspath(flybody.__file__)))
    for parts in (("assets", "fruitfly.xml"),
                  ("assets", "mujoco_assets", "fruitfly.xml"),
                  ("assets", "mujoco_assets", "fly", "fruitfly.xml"),
                  ("fruitfly.xml",)):
        candidate = base.joinpath(*parts)
        if candidate.is_file():
            return candidate
    for directory, dirnames, filenames in os.walk(base):
        if "fruitfly.xml" in filenames:
            return Path(directory) / "fruitfly.xml"
        if str(directory).count(os.sep) - str(base).count(os.sep) >= 3:
            dirnames[:] = []
    raise SystemExit(f"could not find the Flybody XML used by the wrapper under {base}")


def read_report(side):
    path = REPORTS / f"banana-choice-orn-s7-{side}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    frames = raw["frames"]
    if len(frames) < 1 or any("fly_qpos" not in f for f in frames):
        raise SystemExit(f"missing ORN frames or fly_qpos in {path}; rerun the ORN choice experiment")
    return raw, frames


def main():
    left_raw, left = read_report("left")
    right_raw, right = read_report("right")
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")
    start = float(left[0]["t"])
    if abs(start - float(right[0]["t"])) > 1e-9:
        raise SystemExit("the two reports do not start at the same time")
    ends = [float(left[-1]["t"]), float(right[-1]["t"])]
    end = max(ends)
    timeline = np.arange(start, end + 1e-9, 0.5 / FPS)
    model = mujoco.MjModel.from_xml_path(str(wrapper_fly_xml()))
    thorax = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
    if thorax < 0:
        raise SystemExit("Flybody XML is missing the wrapper's thorax body")
    for side, frames in (("left", left), ("right", right)):
        for idx, frame in enumerate(frames):
            if len(frame["fly_qpos"]) != model.nq:
                raise SystemExit(f"{side} frame {idx} qpos size {len(frame['fly_qpos'])} != Flybody XML nq {model.nq}")
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), PANEL_W)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), VIEW_H)
    model.vis.map.zfar = max(float(model.vis.map.zfar), 1000.0)
    model.vis.headlight.ambient[:] = (0.38, 0.38, 0.38)
    model.vis.headlight.diffuse[:] = (0.72, 0.72, 0.72)
    model.vis.headlight.specular[:] = (0.20, 0.20, 0.20)
    data = [mujoco.MjData(model), mujoco.MjData(model)]
    renderers = [mujoco.Renderer(model, height=VIEW_H, width=PANEL_W) for _ in range(2)]
    cameras = []
    for _ in range(2):
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation = 0.55, 120.0, -25.0
        cameras.append(cam)

    reports = [(left_raw, left, "왼쪽 냄새원", "left"),
               (right_raw, right, "오른쪽 냄새원", "right")]
    fruit_base = np.asarray(guard._banana_pts(), float)
    fruits = [("left", fruit_base + [0.0, -0.10, 0.0]),
              ("right", fruit_base + [0.0, 0.10, 0.0])]
    all_xy = [fruit[:, :2] for _, fruit in fruits]
    all_xy.extend(np.asarray([f["xyz"][:2] for f in frames], float) for _, frames, _, _ in reports)
    xy_all = np.vstack(all_xy)
    lo, hi = xy_all.min(0), xy_all.max(0)
    span = hi - lo
    # Common equal-aspect viewport includes both complete fruit geometries and both trajectories.
    bounds_center = (lo + hi) * 0.5
    extent = max(float(span.max()) * 1.12, 0.02)
    map_scale = min((PANEL_W - 48) / extent, 112 / extent)
    global_rate = max(1.0, max(float(f.get(k, 0.0)) for _, fs, _, _ in reports for f in fs
                               for k in ("orn_l_hz", "orn_r_hz")))
    font_title, font_body, font_small = font(20), font(15), font(12)

    def frame_index(frames, t):
        return max(0, min(len(frames) - 1,
                          int(np.searchsorted([float(f["t"]) for f in frames], t, side="right") - 1)))

    def px(x0, point):
        center_x = x0 + PANEL_W / 2
        center_y = 572
        return (center_x + (point[0] - bounds_center[0]) * map_scale,
                center_y - (point[1] - bounds_center[1]) * map_scale)

    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
         "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(OUT)],
        stdin=subprocess.PIPE,
    )
    try:
        for t in timeline:
            canvas = Image.new("RGB", (W, H), (15, 18, 24))
            draw = ImageDraw.Draw(canvas)
            draw.text((18, 8), "ORN 입력과 관절 비행 비교 · 조향은 비율 기반 공학적 decoder · 재생 0.5배속",
                      font=font_title, fill="white")
            for j, (raw, frames, label, scented_side) in enumerate(reports):
                x0 = j * PANEL_W
                idx = frame_index(frames, min(t, ends[j]))
                fr = frames[idx]
                fq = np.asarray(fr["fly_qpos"], float)
                if fq.size != model.nq:
                    raise SystemExit(f"{scented_side} frame qpos size changed during rendering")
                data[j].qpos[:] = fq
                mujoco.mj_forward(model, data[j])
                cameras[j].lookat[:] = data[j].xpos[thorax]
                renderers[j].update_scene(data[j], camera=cameras[j])
                canvas.paste(Image.fromarray(renderers[j].render()), (x0, TITLE_H))
                draw.text((x0 + 12, TITLE_H + 8), label, font=font_body, fill=(255, 220, 130))
                if t > ends[j]:
                    draw.rounded_rectangle((x0 + PANEL_W - 145, TITLE_H + 8, x0 + PANEL_W - 12, TITLE_H + 35),
                                           radius=5, fill=(75, 45, 42))
                    draw.text((x0 + PANEL_W - 136, TITLE_H + 11), "기록 종료 · 마지막 자세", font=font_small, fill="white")

                # Equal scale and center in each panel; show both fruit curves and the recorded XY path.
                for fruit_side, fruit in fruits:
                    color = (250, 176, 60) if fruit_side == scented_side else (145, 151, 163)
                    pts = [px(x0, p) for p in fruit[:, :2]]
                    if len(pts) > 1:
                        draw.line(pts, fill=color, width=5)
                    draw.text((pts[0][0], pts[0][1] - 14), "향" if fruit_side == scented_side else "무향",
                              font=font_small, fill=color)
                traj = [px(x0, np.asarray(f["xyz"], float)[:2]) for f in frames[:idx + 1]]
                if len(traj) > 1:
                    draw.line(traj, fill=(65, 202, 232), width=3)
                draw.ellipse((traj[-1][0] - 4, traj[-1][1] - 4, traj[-1][0] + 4, traj[-1][1] + 4),
                             fill=(65, 202, 232))
                entry_t = raw.get("result", {}).get("entry_time")
                if entry_t is not None and float(t) >= float(entry_t):
                    entry_idx = frame_index(frames, float(entry_t))
                    ep = px(x0, np.asarray(frames[entry_idx]["xyz"], float)[:2])
                    draw.ellipse((ep[0] - 8, ep[1] - 8, ep[0] + 8, ep[1] + 8), outline=(255, 90, 90), width=3)
                    draw.text((x0 + 10, 515), f"2 cm 진입 {float(entry_t):.3f}s", font=font_small, fill=(255, 120, 120))
                else:
                    draw.text((x0 + 10, 515), "2 cm 진입 기록 없음", font=font_small, fill=(190, 195, 205))
                choice = raw.get("result", {}).get("choice", "미기록")
                draw.text((x0 + 230, 515), f"결과 {choice} · t={float(fr['t']):.2f}s", font=font_small, fill="white")

                # Shared rate scale across the two trials; only observed samples are plotted.
                history = frames[:idx + 1][-120:]
                graph_x, graph_y, graph_w, graph_h = x0 + 18, 657, PANEL_W - 36, 75
                draw.line((graph_x, graph_y + graph_h, graph_x + graph_w, graph_y + graph_h), fill=(115, 122, 132))
                for hi, hf in enumerate(history):
                    xx = graph_x + hi * graph_w / max(1, len(history) - 1)
                    for key, color, off in (("orn_l_hz", (250, 176, 60), -1), ("orn_r_hz", (80, 208, 235), 1)):
                        yy = graph_y + graph_h - graph_h * float(hf.get(key, 0.0)) / global_rate
                        draw.line((xx + off, graph_y + graph_h, xx + off, yy), fill=color, width=2)
                draw.text((graph_x, 635), f"측정 ORN 평균 발화율 (공통 축 0–{global_rate:.0f} Hz) · L {fr.get('orn_l_hz', 0):.1f} / R {fr.get('orn_r_hz', 0):.1f} Hz",
                          font=font_small, fill="white")
            proc.stdin.write(np.asarray(canvas).tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
        for renderer in renderers:
            renderer.close()
    if proc.returncode:
        raise SystemExit(f"ffmpeg exited with {proc.returncode}")
    print(f"wrote {OUT}; recorded timeline {start:.3f}-{end:.3f}s, per-condition frozen marker after each recorded end")


if __name__ == "__main__":
    main()
