"""Render the recorded kitchen-pilot flights as synchronized overview movies.

The fly is a small visual marker driven by the measured XYZ and yaw fields in
the archived trial JSON. Its body/wing geometry is illustrative, not the
recorded Flybody mesh. Eyes in the inset are the measured captured images.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from . import OUT, ROOT, trial_paths
from .scene import build_model

WIDTH, HEIGHT, FPS = 1600, 900, 30
VIEW_W, VIEW_H = 960, 900


def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = [
        Path("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _draw_panel(image, document, eyes, frame_index: int) -> None:
    from PIL import Image, ImageDraw

    draw = ImageDraw.Draw(image)
    panel_x = VIEW_W
    draw.rectangle((panel_x, 0, WIDTH, HEIGHT), fill=(249, 249, 246))
    draw.text((panel_x + 24, 20), "KITCHEN PILOT", fill=(31, 47, 54), font=_font(25, True))
    meta = document.get("metadata", {})
    result = document.get("result", {})
    condition = document.get("condition", "unknown")
    draw.text((panel_x + 24, 56), f"Condition: {condition.upper()}   |   seed {document.get('seed', '?')}",
              fill=(63, 76, 79), font=_font(17))

    frames = document["frames"]
    frame = frames[frame_index]
    pos = np.asarray(frame["xyz_m"], dtype=float)
    yaw = float(frame["yaw_rad"])
    time_s = float(frame["t_s"])
    gaps_cm = np.asarray(frame["surface_gap_m"], dtype=float) * 100.0
    nearest = int(np.argmin(gaps_cm))
    gap_cm = float(gaps_cm[nearest])
    draw.text((panel_x + 24, 95), f"t = {time_s:5.2f} s", fill=(28, 42, 48), font=_font(29, True))
    draw.text((panel_x + 24, 135), f"Nearest gap: {gap_cm:+.2f} cm  (entry at 2 cm)",
              fill=(30, 93, 76) if gap_cm > 2.0 else (165, 78, 32), font=_font(16, True))
    draw.text((panel_x + 24, 163), f"Banana {nearest + 1}  |  yaw {np.degrees(yaw):+.0f}°",
              fill=(80, 90, 90), font=_font(15))

    eye_x = panel_x + 24
    chart_x = panel_x + 324
    eye_width, eye_height = 276, 207
    for title, key, y in (("LEFT EYE", "left", 204), ("RIGHT EYE", "right", 458)):
        draw.text((eye_x, y), title, fill=(50, 62, 67), font=_font(14, True))
        rgb = np.asarray(eyes[key][frame_index], dtype=np.uint8)
        eye = Image.fromarray(rgb).resize((eye_width, eye_height), Image.Resampling.NEAREST)
        image.paste(eye, (eye_x, y + 24))
        draw.rectangle((eye_x - 1, y + 23, eye_x + eye_width + 1, y + eye_height + 24),
                       outline=(183, 188, 182), width=1)

    # Measured XY path in world metres, with fruit centres and the live marker.
    graph = (chart_x, 240, WIDTH - 24, 556)
    x0, y0, x1, y1 = graph
    draw.text((x0, 204), "MEASURED XY + HEADING (m)", fill=(50, 62, 67), font=_font(14, True))
    draw.rectangle(graph, fill=(255, 255, 255), outline=(185, 190, 184), width=1)
    all_xy = np.asarray([f["xyz_m"][:2] for f in frames], dtype=float)
    banana_xyz = np.asarray(meta["scene"]["banana_centers_xyz_m"], dtype=float)
    cloud = np.vstack((all_xy, banana_xyz[:, :2]))
    lo, hi = cloud.min(axis=0) - 0.12, cloud.max(axis=0) + 0.12
    lo[0], hi[0] = min(lo[0], -1.3), max(hi[0], 0.2)
    lo[1], hi[1] = min(lo[1], -1.0), max(hi[1], 1.0)

    def xy_to_px(point):
        p = (np.asarray(point[:2]) - lo) / np.maximum(hi - lo, 1e-9)
        return (int(x0 + p[0] * (x1 - x0)), int(y1 - p[1] * (y1 - y0)))

    for axis in (0, 1):
        for frac in (0.25, 0.5, 0.75):
            if axis == 0:
                xx = x0 + int(frac * (x1 - x0))
                draw.line((xx, y0, xx, y1), fill=(235, 237, 232), width=1)
                val = lo[0] + frac * (hi[0] - lo[0])
                draw.text((xx - 16, y1 + 4), f"{val:.1f}", fill=(104, 111, 108), font=_font(11))
            else:
                yy = y1 - int(frac * (y1 - y0))
                draw.line((x0, yy, x1, yy), fill=(235, 237, 232), width=1)
    pts = [xy_to_px(p) for p in all_xy[:frame_index + 1]]
    if len(pts) > 1:
        draw.line(pts, fill=(47, 125, 173), width=3)
    for center in banana_xyz:
        px = xy_to_px(center)
        draw.ellipse((px[0] - 5, px[1] - 5, px[0] + 5, px[1] + 5), fill=(221, 172, 29), outline=(117, 91, 17))
    current = xy_to_px(pos)
    draw.ellipse((current[0] - 7, current[1] - 7, current[0] + 7, current[1] + 7),
                 fill=(218, 76, 48), outline=(112, 34, 24), width=2)
    # The arrow gives the measured yaw in the same world XY convention as the path.
    heading_end = xy_to_px(pos[:2] + 0.065 * np.array([np.cos(yaw), np.sin(yaw)]))
    draw.line((current[0], current[1], heading_end[0], heading_end[1]), fill=(135, 38, 27), width=4)
    draw.ellipse((heading_end[0] - 3, heading_end[1] - 3, heading_end[0] + 3, heading_end[1] + 3),
                 fill=(135, 38, 27))
    draw.text((x0 + 8, y0 + 8), "fly heading arrow   • fruit", fill=(65, 73, 70), font=_font(12))

    # Per-frame measured neural output, preserving both side means.
    dn = frame.get("dn_type_means", {})
    y = 704
    draw.text((panel_x + 24, y), "FROZEN DN POPULATION MEANS (spikes / 10 ms)",
              fill=(50, 62, 67), font=_font(14, True))
    for name in ("DNbe001", "DNge133"):
        lr = dn.get(name, [0.0, 0.0])
        draw.text((panel_x + 24, y + 30), f"{name:8s}  L {float(lr[0]):6.2f}    R {float(lr[1]):6.2f}",
                  fill=(49, 81, 100), font=_font(17))
        y += 31
    draw.text((panel_x + 24, 804), f"XYZ: ({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:.3f}) m",
              fill=(80, 90, 90), font=_font(13))
    draw.text((panel_x + 24, 827), f"Outcome: {result.get('outcome', document.get('status', 'unknown'))}",
              fill=(80, 90, 90), font=_font(13))
    draw.text((panel_x + 24, 852), "Marker geometry is illustrative; position and yaw are measured.",
              fill=(92, 99, 96), font=_font(11))
    draw.text((panel_x + 24, 873), "Fruit are stationary proxies; eye insets are captured RGB.",
              fill=(92, 99, 96), font=_font(11))


def render_trial(json_path: Path, out_dir: Path | None = None, *, force: bool = False) -> Path:
    import mujoco
    from PIL import Image, ImageDraw
    import dp1m_movie

    json_path = Path(json_path)
    document = json.loads(json_path.read_text(encoding="utf-8"))
    if document.get("status") not in ("duration_reached", "solid_crossing"):
        raise ValueError(f"trial is not complete: {document.get('status')}")
    frames = document["frames"]
    if not frames:
        raise ValueError("trial JSON has no recorded frames")
    eye_path = ROOT / document["metadata"]["artifacts"]["eyes_npz"]
    with np.load(eye_path) as archive:
        eyes = {key: archive[key] for key in ("left", "right")}
    if len(eyes["left"]) != len(frames) or len(eyes["right"]) != len(frames):
        raise ValueError("eye image and trial frame counts differ")
    if out_dir is None:
        out_dir = json_path.parent
    out_dir = Path(out_dir)
    condition = document["condition"]
    seed = int(document["seed"])
    paths = trial_paths(out_dir, seed, condition)
    video_path = paths["video"]
    log_path = paths["render_log"]
    if video_path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {video_path}; pass --force")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(include_visual_fly=True)
    model.vis.map.znear = 0.01
    model.vis.map.zfar = 10.0
    # A slightly softer fill keeps the neutral kitchen materials from clipping.
    model.vis.headlight.ambient[:] = [0.35, 0.35, 0.35]
    model.vis.headlight.diffuse[:] = [0.45, 0.45, 0.45]
    model.light_diffuse[:] *= 0.5
    model.light_ambient[:] *= 0.6
    # The marker is intentionally enlarged so it remains legible at overview scale.
    for name in ("visual_fly_body", "visual_fly_thorax", "visual_fly_wing_-1", "visual_fly_wing_1"):
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        model.geom_size[geom_id] *= 3.5
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=VIEW_H, width=VIEW_W)
    qpos0 = np.asarray(frames[0].get("fly_qpos", []), dtype=float)
    fly_renderer = dp1m_movie.FlyRenderer(qpos0, float(frames[0]["yaw_rad"]))
    if any(len(frame.get("fly_qpos", [])) != fly_renderer.model.nq for frame in frames):
        renderer.close()
        fly_renderer.close()
        raise ValueError("recorded Flybody qpos size does not match the Flybody movie model")
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.95]
    cam.distance = 2.9
    cam.azimuth = 180
    cam.elevation = -25
    fly_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "visual_fly")
    mocap_id = int(model.body_mocapid[fly_id])
    out_count = max(2, int(round(float(frames[-1]["t_s"]) * FPS)))
    chosen = np.rint(np.arange(out_count) * (len(frames) - 1) / out_count).astype(int)
    executable = "ffmpeg"
    cmd = [executable, "-y" if force else "-n", "-loglevel", "warning", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
           "-an", "-c:v", "h264_nvenc", "-preset", "p5", "-pix_fmt", "yuv420p", str(video_path)]
    log_lines = [f"command={' '.join(cmd)}", f"renderer=MuJoCo Renderer/OpenGL",
                 f"scene_camera=free lookat={cam.lookat.tolist()} distance={cam.distance} azimuth={cam.azimuth} elevation={cam.elevation}",
                 "fly_inset=experiments.dp1m_movie.FlyRenderer using recorded fly_qpos with fixed initial yaw calibration",
                 f"recorded_final_t_s={frames[-1]['t_s']} rendered_final_t_s={frames[int(chosen[-1])]['t_s']}"]
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        with log_path.open("w", encoding="utf-8") as log:
            log.write("\n".join(log_lines) + "\n")
            log.flush()
            for out_index, frame_index in enumerate(chosen):
                row = frames[frame_index]
                pos = np.asarray(row["xyz_m"], dtype=float)
                yaw = float(row["yaw_rad"])
                data.mocap_pos[mocap_id] = pos
                data.mocap_quat[mocap_id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                rgb = np.asarray(renderer.render(), dtype=np.uint8)
                image = Image.new("RGB", (WIDTH, HEIGHT), (249, 249, 246))
                image.paste(Image.fromarray(rgb), (0, 0))
                fly_image = fly_renderer.render(row["fly_qpos"], yaw)
                fly_image = fly_image.resize((195, 150), Image.Resampling.LANCZOS)
                inset_x, inset_y = 18, HEIGHT - 174
                image.paste(fly_image, (inset_x, inset_y))
                draw = ImageDraw.Draw(image)
                draw.rectangle((inset_x - 1, inset_y - 1, inset_x + 195, inset_y + 150),
                               outline=(55, 64, 64), width=2)
                draw.rectangle((inset_x, inset_y - 22, inset_x + 195, inset_y), fill=(249, 249, 246))
                draw.text((inset_x + 3, inset_y - 21), "ACTUAL FLYBODY qpos", fill=(44, 58, 62), font=_font(11, True))
                _draw_panel(image, document, eyes, int(frame_index))
                pipe.stdin.write(np.asarray(image, dtype=np.uint8).tobytes())
                if out_index % 30 == 0:
                    log.write(f"rendered={out_index + 1}/{len(chosen)} t_s={row['t_s']}\n")
                    log.flush()
            pipe.stdin.close()
        stderr = pipe.stderr.read().decode("utf-8", errors="replace")
        code = pipe.wait()
        if stderr:
            with log_path.open("a", encoding="utf-8") as log:
                log.write("ffmpeg_stderr:\n" + stderr + "\n")
        if code:
            raise RuntimeError(f"ffmpeg exited {code}; see {log_path}")
        try:
            from OpenGL import GL

            ctx = getattr(renderer, "_gl_context", None)
            if ctx:
                ctx.make_current()
            def decode(value):
                return value.decode("utf-8", "replace") if value else "unavailable"
            gl_details = {key: decode(GL.glGetString(enum)) for key, enum in
                          (("vendor", GL.GL_VENDOR), ("renderer", GL.GL_RENDERER), ("version", GL.GL_VERSION))}
        except Exception as exc:
            gl_details = {"error": f"{type(exc).__name__}: {exc}"}
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"frames={len(chosen)} fps={FPS} output={video_path}\n")
            log.write(f"OpenGL={json.dumps(gl_details)}\nencoder=h264_nvenc preset=p5\n")
    finally:
        renderer.close()
        fly_renderer.close()
        if pipe.poll() is None:
            pipe.kill()
    return video_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="*", type=Path, help="completed trial JSON paths")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    trial_jsons = args.trials or sorted(args.out_dir.glob("s*-*.json"))
    if not trial_jsons:
        parser.error("no completed trial JSON files found")
    for path in trial_jsons:
        print(render_trial(path, args.out_dir, force=args.force), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
