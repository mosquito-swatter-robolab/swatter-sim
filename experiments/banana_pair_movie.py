"""Render a synchronized near-start comparison of the recorded guard OFF/ON runs."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from banana_physics import load_physical_model

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "banana-upwind-nearstart.json"
OUT = ROOT / "reports" / "banana-nearstart-paired.mp4"
PREVIEW = ROOT / "reports" / "banana-nearstart-paired-preview.png"
W, H, FPS = 1280, 720, 25
PANEL_W, VIEW_H, HEADER_H = 640, 360, 58
BG, FG = (13, 17, 24), (237, 241, 247)
OFF, ON = (247, 174, 68), (76, 211, 226)
FLY = (255, 83, 165)
FRUIT = np.array([0.015, -0.06462, 0.52114])
END_T = 0.808
PLAYBACK = 0.25


def font(size, bold=False):
    path = r"C:\Windows\Fonts\malgunbd.ttf" if bold else r"C:\Windows\Fonts\malgun.ttf"
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def get_event(raw, key):
    value = raw.get("results", {}).get("first_events", {}).get(key)
    if value is None:
        raise SystemExit(f"required recorded event missing: results.first_events.{key}")
    return float(value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, default=REPORT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--preview", type=Path, default=PREVIEW)
    args = ap.parse_args()
    raw = json.loads(args.report.read_text(encoding="utf-8"))
    frames = raw["frames"]
    # Keep the next logged fly sample only as an interpolation endpoint at contact;
    # playback time is clamped to END_T so no post-contact flight is shown.
    frames = [f for f in frames if float(f["t"]) <= END_T + 0.02 and
              (f.get("robot_q_on") is not None or f.get("robot_q_off") is not None
               or float(f["t"]) > END_T)]
    if len(frames) < 2:
        raise SystemExit("not enough paired recorded frames")

    delivered = get_event(raw, "sensor_on_t")
    entry_value = raw.get("results", {}).get("on", {}).get("fly_banana_first_entry_t")
    contact_value = raw.get("results", {}).get("on", {}).get("fly_banana_contact_t")
    if entry_value is None or contact_value is None:
        raise SystemExit("required recorded ON events missing: zone entry or fruit contact")
    entry, contact = float(entry_value), float(contact_value)
    # Joint 0 is the base actuator in the recorded six-joint robot state.
    divergence = next((float(f["t"]) for f in frames
                       if f.get("robot_q_on") is not None and f.get("robot_q_off") is not None
                       and abs(float(f["robot_q_on"][0]) - float(f["robot_q_off"][0])) > np.deg2rad(1)), None)
    if divergence is None:
        raise SystemExit("기록된 ON/OFF 베이스 각도 차이가 1°를 넘는 시점이 없습니다")
    times = np.array([float(f["t"]) for f in frames])
    model, _ = load_physical_model()
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), PANEL_W)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), VIEW_H)
    model.vis.headlight.ambient[:] = (0.42, 0.42, 0.42)
    model.vis.headlight.diffuse[:] = (0.7, 0.7, 0.7)
    data = [mujoco.MjData(model), mujoco.MjData(model)]
    renderer = mujoco.Renderer(model, height=VIEW_H, width=PANEL_W)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = FRUIT + np.array([0.055, 0.0, 0.0])
    camera.distance, camera.azimuth, camera.elevation = 0.34, 90.0, -12.0
    f_title, f_main, f_small = font(24, True), font(19, True), font(15)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    total_frames = int(round((END_T / PLAYBACK + 1.0) * FPS))
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
         "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(args.out)],
        stdin=subprocess.PIPE)

    def sample(t):
        i = int(np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(frames) - 1))
        j = min(i + 1, len(frames) - 1)
        a, b = frames[i], frames[j]
        span = float(b["t"]) - float(a["t"])
        u = 0.0 if span <= 0 else float(np.clip((t - float(a["t"])) / span, 0, 1))
        pos = np.asarray(a["fly_xyz_m"], float) * (1-u) + np.asarray(b["fly_xyz_m"], float) * u
        # Interpolation may use the next sample to locate contact precisely;
        # the displayed time remains clamped at the recorded contact event.
        return a, b, u, pos

    def render_panel(condition, t, x, label, color):
        a, b, u, pos = sample(t)
        key = "robot_q_" + condition
        qa = a.get(key)
        qb = b.get(key)
        if qa is None:
            qa = next(f[key] for f in reversed(frames[:frames.index(a)+1]) if f.get(key) is not None)
        if qb is None:
            qb = qa
        q = np.asarray(qa, float) * (1-u) + np.asarray(qb, float) * u
        d = data[0 if condition == "off" else 1]
        d.qpos[:min(len(q), model.nq)] = q[:model.nq]
        if model.nmocap:
            d.mocap_pos[0] = pos
        mujoco.mj_forward(model, d)
        renderer.update_scene(d, camera=camera)
        scene = renderer.scene
        # A legible visualization marker; recorded position and robot state remain untouched.
        if scene.ngeom < scene.maxgeom:
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.006),
                                pos, np.eye(3).ravel(), np.array([1.0, .25, .58, 1.0]))
            scene.ngeom += 1
        image = Image.fromarray(renderer.render())
        canvas.paste(image, (x, HEADER_H))
        draw.rectangle((x, 0, x+PANEL_W-1, HEADER_H-1), fill=(33, 40, 52))
        draw.text((x+18, 15), label, font=f_title, fill=color)
        draw.text((x+PANEL_W-215, 20), f"t = {t:0.3f} s", font=f_main, fill=FG)

    saved = False
    try:
        for k in range(total_frames):
            sim_t = min(END_T, k / FPS * PLAYBACK)
            canvas = Image.new("RGB", (W, H), BG)
            draw = ImageDraw.Draw(canvas)
            render_panel("off", sim_t, 0, "가드 OFF", OFF)
            render_panel("on", sim_t, PANEL_W, "가드 ON", ON)
            draw = ImageDraw.Draw(canvas)
            # Timeline is calibrated to the simulation clock, not playback time.
            y0, y1, x0, x1 = 475, 490, 100, W-100
            draw.line((x0, (y0+y1)//2, x1, (y0+y1)//2), fill=(91, 103, 121), width=3)
            events = [(delivered, "센서 전달", (255, 221, 124)),
                      (divergence, "베이스 각도 차이 > 1°", (196, 156, 255)),
                      (entry, "2 cm 구역 진입", (119, 218, 150)),
                      (contact, "바나나 접촉", (255, 116, 132))]
            for et, name, col in events:
                px = x0 + (x1-x0) * et / END_T
                draw.line((px, y0-10, px, y1+10), fill=col, width=3)
                draw.ellipse((px-5, (y0+y1)//2-5, px+5, (y0+y1)//2+5), fill=col)
            # Compact event legend keeps all timestamps explicit and readable.
            for row, (et, name, col) in enumerate(events):
                colx = 100 + (row % 2) * 560
                yy = 525 + (row // 2) * 34
                draw.ellipse((colx, yy+5, colx+11, yy+16), fill=col)
                draw.text((colx+20, yy), f"{name}: {et:.3f}초", font=f_main, fill=FG)
            draw.text((100, 610), "기록된 6개 관절 상태를 사용했습니다. 두 화면은 같은 파리 위치와 카메라를 사용합니다.",
                      font=f_small, fill=(187, 197, 211))
            draw.text((100, 638), "재생 속도 0.25배  ·  분홍 점은 기록된 파리 위치  ·  기록된 접촉 시점에서 영상이 끝납니다.",
                      font=f_small, fill=(187, 197, 211))
            if sim_t >= contact:
                draw.rectangle((0, 672, W, H), fill=(49, 27, 35))
                draw.text((100, 680), f"접촉 {contact:.3f}초 — 기록된 사건 시점에서 비교를 마칩니다", font=f_main, fill=(255, 202, 205))
            proc.stdin.write(np.asarray(canvas).tobytes())
            if not saved and sim_t >= divergence:
                canvas.save(args.preview)
                saved = True
    finally:
        proc.stdin.close()
        proc.wait()
        renderer.close()
    if proc.returncode:
        raise SystemExit(f"ffmpeg exited with {proc.returncode}")
    if not saved:
        raise SystemExit("preview frame was not saved")
    print(f"wrote {args.out} ({total_frames} frames, {FPS} fps)")
    print(f"wrote {args.preview}")


if __name__ == "__main__":
    main()
