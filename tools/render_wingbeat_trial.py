"""Render recorded wingbeat hover trials as 3D review movies.

The renderer replays only states in the trajectory CSV. It loads the same
independent SI Anopheles MJCF used by ``wingbeat_hover.py``, applies that
producer's documented in-memory wing-joint setup, and writes an actual MuJoCo
view beside a world-height timeline and a first-three-cycles wing-angle inset.
No interpolation, contact synthesis, or flight force is added here.

Run from the simulator root with its .venv active:
    python tools/render_wingbeat_trial.py
"""
from __future__ import annotations

import bisect
import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/mosquito-wingbeat-01"
MODEL_PATH = ROOT / "src/swatter/assets/anopheles_coluzzii/model.xml"
WIDTH, HEIGHT, FPS = 1600, 900, 30
PLAYBACK_SLOWDOWN = 60.0
MIN_VIDEO_SECONDS = 6.0
SOURCE_SET = "final"
BG = (247, 248, 249)
PANEL = (253, 253, 253)
INK = (28, 37, 47)
MUTED = (92, 101, 110)
GRID = (229, 233, 237)
AXIS = (176, 184, 192)
BLUE = (33, 105, 172)
ORANGE = (196, 72, 44)
GREEN = (75, 139, 94)
RED = (198, 54, 54)
PITCH = math.radians(47.5)


def load_font(size: int, bold: bool = False):
    paths = (("C:/Windows/Fonts/arialbd.ttf",) if bold else ("C:/Windows/Fonts/arial.ttf",))
    for path in paths + ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def load_rows(path: Path):
    required = ["time_s", "x_m", "y_m", "z_m", "q_w", "q_x", "q_y", "q_z", "contact"]
    required += [f"wing_{side}_{joint}_rad" for side in "LR"
                 for joint in ("stroke", "deviation", "feather")]
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        missing = [name for name in required if name not in fields]
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
        rows = []
        for line, raw in enumerate(reader, 2):
            try:
                row = {name: float(raw[name]) for name in required}
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line} has a nonnumeric required value") from exc
            if not all(math.isfinite(value) for value in row.values()):
                raise ValueError(f"{path}:{line} has a non-finite required value")
            rows.append(row)
    if len(rows) < 2:
        raise ValueError(f"{path} needs at least two recorded states")
    times = [row["time_s"] for row in rows]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(f"{path} time_s must strictly increase")
    return rows


def configure_model(wing_length_mm: float | None = None, mesh_path: Path | None = None):
    """Build the producer's documented runtime variant of the saved MJCF."""
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    if mesh_path is not None:
        mesh_path = Path(mesh_path).resolve()
        if not mesh_path.is_file():
            raise FileNotFoundError(f"alternate wing mesh does not exist: {mesh_path}")
        spec.mesh("wing_outline").file = str(mesh_path)
    if wing_length_mm is not None:
        if not math.isfinite(wing_length_mm) or wing_length_mm <= 0:
            raise ValueError("wing_length_mm must be a finite positive number")
        # The source outline is normalized to 2.5 mm in local Y. Scale the
        # in-memory mesh before compilation; MjSpec is freshly loaded per call.
        mesh = spec.mesh("wing_outline")
        scale = list(mesh.scale)
        scale[1] *= wing_length_mm / 2.5
        mesh.scale = tuple(scale)
    floor = spec.geom("ground")
    floor.size = (2.0, 2.0, 0.1)
    floor.pos = (0.0, 0.0, 0.0)
    floor.rgba = (0.83, 0.85, 0.87, 1.0)
    floor.contype = 0
    floor.conaffinity = 0
    model = spec.compile()
    mujoco.mj_setTotalmass(model, 1.23e-6)
    model.body_mass[:] *= 1e6
    model.body_inertia[:] *= 1e6
    model.opt.timestep = 1e-5
    model.opt.gravity[:] = (0.0, 0.0, -9.81)
    model.opt.density = 0.0
    model.opt.viscosity = 0.0
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    for joint_id in range(model.njnt):
        if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_HINGE):
            model.jnt_limited[joint_id] = 0
            model.jnt_range[joint_id] = (-1e6, 1e6)
            dof = int(model.jnt_dofadr[joint_id])
            model.dof_armature[dof] = 0.0
            model.dof_damping[dof] = 0.0

    joint_ids = {}
    for side in "LR":
        for kind in ("stroke", "deviation", "feather"):
            name = f"wing_{side}_{kind}_j"
            joint_ids[(side, kind)] = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
            if joint_ids[(side, kind)] < 0:
                raise RuntimeError(f"MJCF has no joint {name}")
    # These are the producer's corrected local, body-frame axes after the
    # stroke-plane correction. Side-specific sign reflection lives in the
    # producer's prescribed angle channels, not a second renderer transform.
    axes = {"stroke": (0.0, 0.0, 1.0),
            "deviation": (1.0, 0.0, 0.0),
            "feather": (0.0, 1.0, 0.0)}
    for (side, kind), joint_id in joint_ids.items():
        model.jnt_axis[joint_id] = axes[kind]
    wing_quat = (math.cos(PITCH / 2), 0.0, math.sin(PITCH / 2), 0.0)
    wing_ids = []
    for side in "LR":
        body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"wing_{side}"))
        model.body_quat[body_id] = wing_quat
        wing_ids.append(body_id)
    # Match the producer's internal mg-scale mass convention. No stepping is
    # done here; all rendered qpos values still come directly from the CSV.
    mujoco.mj_setConst(model, mujoco.MjData(model))

    root_joint = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root_free"))
    if root_joint < 0:
        raise RuntimeError("MJCF has no root_free joint")
    qadr = int(model.jnt_qposadr[root_joint])
    root_id = int(model.jnt_bodyid[root_joint])
    if int(model.jnt_type[root_joint]) != int(mujoco.mjtJoint.mjJNT_FREE):
        raise RuntimeError("root_free is not a free joint")

    # Bright neutral floor only; no robot or stimulus is added to the review.
    model.vis.global_.offwidth = 1024
    model.vis.global_.offheight = 768
    model.vis.rgba.haze[:] = (0.94, 0.95, 0.96, 1.0)
    model.vis.map.znear = 0.0001
    model.vis.map.zfar = 100.0
    floor_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground"))
    return model, qadr, root_id, joint_ids, wing_ids, floor_id


def cycle_window(rows):
    times = [r["time_s"] for r in rows]
    signal = [r["wing_L_stroke_rad"] for r in rows]
    mean = sum(signal) / len(signal)
    crossings = []
    for i in range(1, len(signal)):
        if signal[i - 1] < mean <= signal[i] and signal[i] != signal[i - 1]:
            frac = (mean - signal[i - 1]) / (signal[i] - signal[i - 1])
            crossings.append(times[i - 1] + frac * (times[i] - times[i - 1]))
    if len(crossings) >= 4:
        periods = [b - a for a, b in zip(crossings[:4], crossings[1:5]) if b > a]
        if periods:
            period = sorted(periods)[len(periods) // 2]
            return crossings[0], min(crossings[0] + 3 * period, times[-1])
    return times[0], min(times[-1], times[0] + 3.0 / 576.60155275)


def plot_panel(draw, rect, title, xlim, ylim, x_label, y_label, font, small):
    draw.rounded_rectangle(rect, radius=8, fill=PANEL, outline=(198, 204, 210), width=2)
    x0, y0, x1, y1 = rect
    draw.text((x0 + 16, y0 + 10), title, fill=INK, font=font)
    plot = (x0 + 72, y0 + 44, x1 - 18, y1 - 48)
    for i in range(5):
        y = plot[1] + i * (plot[3] - plot[1]) / 4
        draw.line((plot[0], y, plot[2], y), fill=GRID, width=1)
        val = ylim[1] - i * (ylim[1] - ylim[0]) / 4
        draw.text((plot[0] - 8, y), f"{val:.4g}", fill=MUTED, font=small, anchor="rm")
    for i in range(5):
        x = plot[0] + i * (plot[2] - plot[0]) / 4
        draw.line((x, plot[1], x, plot[3]), fill=GRID, width=1)
        val = xlim[0] + i * (xlim[1] - xlim[0]) / 4
        draw.text((x, plot[3] + 5), f"{val:.4g}", fill=MUTED, font=small, anchor="ma")
    draw.rectangle(plot, outline=AXIS, width=1)
    draw.text(((plot[0] + plot[2]) / 2, y1 - 18), x_label, fill=MUTED, font=small, anchor="ma")
    return plot


def map_point(plot, xlim, ylim, x, y):
    px = plot[0] + (x - xlim[0]) / max(xlim[1] - xlim[0], 1e-12) * (plot[2] - plot[0])
    py = plot[3] - (y - ylim[0]) / max(ylim[1] - ylim[0], 1e-12) * (plot[3] - plot[1])
    return px, py


def first_contact(rows):
    return next((row["time_s"] for row in rows if row["contact"] > 0), None)


def render_frame(index, frame_count, rows, times, zoom, label, renderer, camera, model, data,
                 qadr, joint_ids, floor_id, duration, slowdown, encoder):
    frame_time = times[0] + (times[-1] - times[0]) * index / max(1, frame_count - 1)
    row_index = min(bisect.bisect_right(times, frame_time) - 1, len(rows) - 1)
    row_index = max(0, row_index)
    row = rows[row_index]
    data.qpos[qadr:qadr + 3] = (row["x_m"], row["y_m"], row["z_m"])
    data.qpos[qadr + 3:qadr + 7] = (row["q_w"], row["q_x"], row["q_y"], row["q_z"])
    for (side, kind), joint_id in joint_ids.items():
        data.qpos[int(model.jnt_qposadr[joint_id])] = row[f"wing_{side}_{kind}_rad"]
    mujoco.mj_forward(model, data)

    # Aim close to the recorded root and turn the view with recorded yaw.
    q = np.array((row["q_w"], row["q_x"], row["q_y"], row["q_z"]), dtype=float)
    w, x, y, z = q / np.linalg.norm(q)
    yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    root_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mosquito_root"))
    camera.lookat[:] = data.xpos[root_id] + np.array((0.0, 0.0, 0.001))
    camera.distance = 0.013
    camera.azimuth = 135.0 + yaw
    camera.elevation = max(-85.0, min(85.0, -(90.0 + pitch)))
    renderer.update_scene(data, camera=camera)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    rgb = renderer.render().copy()
    renderer.enable_segmentation_rendering()
    segmentation = renderer.render()
    renderer.disable_segmentation_rendering()
    # Keep the real ground plane, while giving it the requested bright neutral
    # presentation color regardless of the tiny model light's falloff.
    floor_mask = ((segmentation[:, :, 0] == floor_id) &
                  (segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
    rgb[floor_mask] = (235, 237, 239)
    insect = Image.fromarray(rgb)

    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(canvas)
    title = load_font(27, True)
    header = load_font(18)
    label_font = load_font(17)
    small = load_font(13)
    draw.text((38, 18), "ANOPHELES COLUZZII  |  RECORDED WINGBEAT TRIAL", fill=INK, font=title)
    draw.text((40, 55), f"{label.upper()}   •   final recorded trial   •   playback {slowdown:.0f}× slower",
              fill=MUTED, font=small)
    draw.text((WIDTH - 40, 25), f"sim t = {row['time_s']:.6f} s   |   {index + 1}/{round(duration * FPS)} frames",
              fill=INK, font=header, anchor="ra")
    draw.rounded_rectangle((38, 96, 970, 827), radius=9, fill=(250, 251, 252), outline=(198, 204, 210), width=2)
    canvas.paste(insect.resize((920, 690), Image.Resampling.LANCZOS), (44, 100))
    draw.text((60, 795), "MuJoCo renderer | body pose and six wing joint angles read from trajectory.csv",
              fill=MUTED, font=small)

    # World-frame altitude timeline, anchored to the measured 1 cm start and ±2 mm gate.
    min_z = min(r["z_m"] for r in rows)
    max_z = max(r["z_m"] for r in rows)
    ylim = (min(min_z - 0.00015, 0.008), max(max_z + 0.00015, 0.012))
    xlim = (times[0], times[-1])
    rect = (1000, 98, 1560, 475)
    plot = plot_panel(draw, rect, "WORLD HEIGHT (m)  |  +Z up", xlim, ylim,
                      "simulation time (s)", "height (m)", label_font, small)
    for z in (0.008, 0.010, 0.012):
        if ylim[0] <= z <= ylim[1]:
            y = map_point(plot, xlim, ylim, xlim[0], z)[1]
            draw.line((plot[0], y, plot[2], y), fill=(154, 166, 176), width=1)
    points = [map_point(plot, xlim, ylim, r["time_s"], r["z_m"]) for r in rows]
    if len(points) > 2:
        stride = max(1, len(points) // 4000)
        points = points[::stride] + ([points[-1]] if points[-1] != points[::stride][-1] else [])
    if len(points) >= 2:
        draw.line(points, fill=BLUE, width=3, joint="curve")
    contact = first_contact(rows)
    if contact is not None:
        cx = map_point(plot, xlim, ylim, contact, ylim[0])[0]
        draw.line((cx, plot[1], cx, plot[3]), fill=RED, width=2)
        draw.text((min(cx + 7, plot[2] - 110), plot[1] + 5), f"contact {contact:.4g}s", fill=RED, font=small)
    mx, my = map_point(plot, xlim, ylim, row["time_s"], row["z_m"])
    draw.line((mx, plot[1], mx, plot[3]), fill=(69, 79, 89), width=2)
    draw.ellipse((mx - 5, my - 5, mx + 5, my + 5), fill=BLUE, outline="white", width=1)

    # First three recorded stroke cycles, shown as an inset graph with the current-time cursor.
    z0, z1 = zoom
    zrows = [r for r in rows if z0 <= r["time_s"] <= z1]
    if len(zrows) < 2:
        zrows = rows[:min(100, len(rows))]
        z0, z1 = zrows[0]["time_s"], zrows[-1]["time_s"]
    vals = [r[f"wing_{s}_stroke_rad"] for r in zrows for s in "LR"]
    wing_ylim = (min(vals), max(vals))
    margin = max((wing_ylim[1] - wing_ylim[0]) * 0.08, 0.01)
    wing_ylim = (wing_ylim[0] - margin, wing_ylim[1] + margin)
    wing_rect = (1000, 495, 1560, 827)
    wing_plot = plot_panel(draw, wing_rect, "FIRST 3 RECORDED STROKE CYCLES (rad)", (z0, z1), wing_ylim,
                           "simulation time (s)", "stroke (rad)", label_font, small)
    for side, color in (("L", ORANGE), ("R", BLUE)):
        pts = [map_point(wing_plot, (z0, z1), wing_ylim, r["time_s"], r[f"wing_{side}_stroke_rad"])
               for r in zrows]
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=2, joint="curve")
    if z0 <= row["time_s"] <= z1:
        cx = map_point(wing_plot, (z0, z1), wing_ylim, row["time_s"], wing_ylim[0])[0]
        draw.line((cx, wing_plot[1], cx, wing_plot[3]), fill=(69, 79, 89), width=2)
    draw.line((wing_plot[0] + 14, wing_plot[1] + 13, wing_plot[0] + 34, wing_plot[1] + 13), fill=ORANGE, width=3)
    draw.text((wing_plot[0] + 39, wing_plot[1] + 13), "left", fill=ORANGE, font=small, anchor="lm")
    draw.line((wing_plot[0] + 94, wing_plot[1] + 13, wing_plot[0] + 114, wing_plot[1] + 13), fill=BLUE, width=3)
    draw.text((wing_plot[0] + 119, wing_plot[1] + 13), "right", fill=BLUE, font=small, anchor="lm")

    footer = f"contact: {'none recorded' if contact is None else f'{contact:.6f} s'}   |   encoder: {encoder}   |   {FPS} fps"
    draw.text((40, 852), footer, fill=RED if contact is not None else MUTED, font=small)
    draw.text((WIDTH - 40, 852), "Recorded CSV states only; no interpolation or substitute pose.",
              fill=MUTED, font=small, anchor="ra")
    return canvas


def choose_encoder(ffmpeg: str):
    output = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True).stdout
    return "h264_nvenc" if "h264_nvenc" in output else "libx264"


def encode(rows, label, destination, model, qadr, joint_ids, root_id, wing_ids, floor_id, zoom, ffmpeg, encoder):
    times = [row["time_s"] for row in rows]
    sim_duration = times[-1] - times[0]
    playback_duration = max(MIN_VIDEO_SECONDS, sim_duration * PLAYBACK_SLOWDOWN)
    slowdown = playback_duration / max(sim_duration, 1e-12)
    frame_count = math.ceil(playback_duration * FPS)
    destination.parent.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=768, width=1024)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    data = mujoco.MjData(model)
    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
               "-r", str(FPS), "-i", "-", "-an", "-c:v", encoder, "-pix_fmt", "yuv420p",
               "-movflags", "+faststart"]
    if encoder == "h264_nvenc":
        command += ["-preset", "p4", "-cq", "20"]
    else:
        command += ["-preset", "medium", "-crf", "20"]
    command.append(str(destination))
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for index in range(frame_count):
            image = render_frame(index, frame_count, rows, times, zoom, label, renderer, camera, model, data,
                                 qadr, joint_ids, floor_id, playback_duration, slowdown, encoder)
            process.stdin.write(image.tobytes())
    finally:
        process.stdin.close()
        renderer.close()
    error = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
    if process.wait() != 0:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg {encoder} failed: {error.strip()}")
    return frame_count, playback_duration


def verify_video(path: Path, expected_frames: int):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe is required to verify rendered videos")
    result = subprocess.run([ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
                             "-show_entries", "stream=nb_read_frames,width,height,r_frame_rate",
                             "-of", "default=noprint_wrappers=1", str(path)],
                            capture_output=True, text=True, check=True)
    info = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if int(info.get("nb_read_frames", -1)) != expected_frames:
        raise RuntimeError(f"{path}: frame count mismatch, expected {expected_frames}, got {info}")
    if (int(info.get("width", 0)), int(info.get("height", 0))) != (WIDTH, HEIGHT):
        raise RuntimeError(f"{path}: unexpected dimensions {info}")
    return info


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit(f"missing MJCF model: {MODEL_PATH}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg executable was not found")
    model, qadr, root_id, joint_ids, wing_ids, floor_id = configure_model()
    expected_axes = {"stroke": (0, 0, 1), "deviation": (1, 0, 0), "feather": (0, 1, 0)}
    for (side, kind), joint_id in joint_ids.items():
        if not np.allclose(model.jnt_axis[joint_id], expected_axes[kind]):
            raise RuntimeError(f"configured {side} {kind} axis does not match the corrected producer")
    encoder = choose_encoder(ffmpeg)
    print(f"MuJoCo {mujoco.__version__}; renderer OpenGL; ffmpeg encoder {encoder}")
    for label in ("active", "off"):
        trial_dir = REPORT / SOURCE_SET / label
        output_dir = trial_dir
        trajectory = trial_dir / "trajectory.csv"
        summary_path = trial_dir / "summary.json"
        if not trajectory.is_file() or not summary_path.is_file():
            raise SystemExit(f"missing finalized {label} trajectory or summary under {trial_dir}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("trial") != label:
            raise RuntimeError(f"{summary_path} trial label does not match directory")
        if "stroke Z/deviation X/feather Y" not in summary.get("wing_motion", ""):
            # The producer may phrase its summary differently, but explicit
            # runtime axes remain checked above; print its trace for review.
            print(f"producer summary wing_motion: {summary.get('wing_motion', 'not specified')}")
        rows = load_rows(trajectory)
        zoom = cycle_window(rows)
        destination = output_dir / "review.mp4"
        frame_count, duration = encode(rows, label, destination, model, qadr, joint_ids,
                                       root_id, wing_ids, floor_id, zoom, ffmpeg, encoder)
        info = verify_video(destination, frame_count)
        print(f"{destination}: {info['width']}x{info['height']} {info['r_frame_rate']} fps, "
              f"{frame_count} frames, {duration:.2f}s; rows={len(rows)}, sim={rows[-1]['time_s']-rows[0]['time_s']:.6f}s")


if __name__ == "__main__":
    main()
