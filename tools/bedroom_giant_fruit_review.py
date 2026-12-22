"""Independent checks and review renders for the giant-fruit ON/OFF pair.

The 3D replay uses only the recorded root position/quaternion. It deliberately
does not invent or interpolate unrecorded limb poses. The native room recording
is included as a separate overview panel.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "bedroom-giant-fruit-01"
CONDITIONS = ("on", "off")
FPS = 25
BG = (248, 249, 250)
INK = (26, 34, 43)
ACCENT = (21, 115, 170)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def maybe_float(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    return None if value in (None, "") else float(value)


def pose_xyz(row: dict[str, str]) -> np.ndarray:
    return np.array([float(row[f"root_{axis}_cm"]) for axis in "xyz"], dtype=float)


def quat_x_axis(row: dict[str, str]) -> np.ndarray:
    w, x, y, z = (float(row[f"quat_{component}"]) for component in "wxyz")
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z),
                     2 * (x * z - w * y)], dtype=float)


def quat_norm_error(row: dict[str, str]) -> float:
    q = np.array([float(row[f"quat_{component}"]) for component in "wxyz"])
    return abs(float(np.linalg.norm(q)) - 1.0)


def parse_pairs(value: str) -> list[str]:
    # The producer records "giant_apple:<geom>;<geom>"; every semicolon-separated
    # name belongs to the apple, although only the first is prefixed by the CSV writer.
    if not value:
        return []
    if ":" not in value:
        return []
    fruit, names = value.split(":", 1)
    return [f"{fruit}:{name}" for name in names.split(";") if name]


def intervals(times: np.ndarray, mask: np.ndarray) -> list[dict[str, float]]:
    if len(times) < 2 or not mask.any():
        return []
    indices = np.flatnonzero(mask)
    groups: list[list[int]] = [[int(indices[0])]]
    dt = float(np.median(np.diff(times)))
    for index in indices[1:]:
        index = int(index)
        if index - groups[-1][-1] > 1:
            groups.append([index])
        else:
            groups[-1].append(index)
    return [{"start_s": float(times[group[0]]), "end_s": float(times[group[-1]]),
             "sampled_span_s": float((len(group) - 1) * dt),
             "sampled_occupancy_duration_s": float(len(group) * dt),
             "sample_count": len(group)} for group in groups]


def event_rows(records: list[dict[str, str]]) -> list[dict[str, Any]]:
    return [{"time_s": maybe_float(row, "sim_time_s"), "event": row.get("event", ""),
             "detail": row.get("detail", "")} for row in records]


def analyze(condition: str) -> dict[str, Any]:
    folder = REPORT / condition
    settings = read_json(folder / "settings.json")
    trajectory = read_csv(folder / "trajectory.csv")
    brain = read_csv(folder / "brain_input.csv")
    events_raw = read_csv(folder / "state_events.csv")
    video_map_path = folder / "videos" / "final" / "frame_trajectory_map.csv"
    video_map = read_csv(video_map_path)
    if not trajectory or not brain:
        raise ValueError(f"incomplete source data for {condition}")
    required = {"sim_time_s", "root_x_cm", "root_y_cm", "root_z_cm", "quat_w", "quat_x", "quat_y", "quat_z",
                "whole_body_surface_gap_cm", "mouth_surface_gap_cm", "tarsal_surface_gap_cm",
                "apple_contact_geom_pairs", "mode"}
    missing = required - trajectory[0].keys()
    if missing:
        raise ValueError(f"{condition} trajectory is missing: {sorted(missing)}")
    times = np.array([float(row["sim_time_s"]) for row in trajectory])
    roots = np.vstack([pose_xyz(row) for row in trajectory])
    fruit = np.array(settings["fruit"]["center_flybody_cm"], dtype=float)
    radius = float(settings["fruit"]["radius_cm"])
    root_gap = np.linalg.norm(roots - fruit[None, :], axis=1) - radius
    wb_gap = np.array([float(row["whole_body_surface_gap_cm"]) for row in trajectory])
    mouth_gap = np.array([float(row["mouth_surface_gap_cm"]) for row in trajectory])
    tarsal_gap = np.array([float(row["tarsal_surface_gap_cm"]) for row in trajectory])
    quat_errors = np.array([quat_norm_error(row) for row in trajectory])
    pairs_by_row = [parse_pairs(row.get("apple_contact_geom_pairs", "")) for row in trajectory]
    pair_names = sorted({pair.split(":", 1)[1] for pairs in pairs_by_row for pair in pairs})
    contact = np.array([bool(pairs) for pairs in pairs_by_row])
    tarsal_contact = np.array([any(any(token in pair.lower() for token in
                                       ("tarsus", "tarsal", "claw")) for pair in pairs)
                               for pairs in pairs_by_row])
    proboscis_contact = np.array([any(any(token in pair.lower() for token in
                                          ("proboscis", "rostrum", "haustellum", "labrum"))
                                          for pair in pairs) for pairs in pairs_by_row])
    events = event_rows(events_raw)
    gusto_rows = [(i, row) for i, row in enumerate(brain)
                   if "gusto" in json.loads(row["ordered_input_keys_json"])]
    mode_rows = [row.get("mode", "") for row in trajectory]
    come_events = [event for event in events if event["event"] == "state_transition" and event["detail"] == "COME"]
    aterriza_events = [event for event in events if event["event"] == "state_transition" and event["detail"] == "ATERRIZA"]
    descanso_events = [event for event in events if event["event"] == "state_transition" and event["detail"] == "DESCANSA"]
    landing_time = aterriza_events[0]["time_s"] if aterriza_events else None
    come_time = come_events[0]["time_s"] if come_events else None
    first_tarsal_idx = int(np.flatnonzero(tarsal_contact)[0]) if tarsal_contact.any() else None
    first_fruit_contact_idx = int(np.flatnonzero(contact)[0]) if contact.any() else None
    dt = float(np.median(np.diff(times))) if len(times) > 1 else None
    initial = settings.get("initial", {})
    tarsal_intervals = intervals(times, tarsal_contact)
    max_tarsal_occupancy = max((interval["sampled_occupancy_duration_s"] for interval in tarsal_intervals), default=0.0)
    total_tarsal_occupancy = float(tarsal_contact.sum() * (dt or 0.0))
    summary_first = read_json(folder / "summary.json").get("first_apple_contact_s")
    actual_first = float(times[first_fruit_contact_idx]) if first_fruit_contact_idx is not None else None
    return {
        "condition": condition,
        "settings": settings,
        "paths": {name: str((folder / name).relative_to(ROOT)).replace("\\", "/") for name in
                  ("settings.json", "trajectory.csv", "brain_input.csv", "state_events.csv",
                   "videos/final/vida_de_mosca.mp4", "videos/final/frame_trajectory_map.csv")},
        "source_sha256": {name: sha256(folder / name) for name in
                          ("settings.json", "trajectory.csv", "brain_input.csv", "state_events.csv",
                           "videos/final/vida_de_mosca.mp4", "videos/final/frame_trajectory_map.csv")},
        "integrity": {"trajectory_rows": len(trajectory), "brain_input_rows": len(brain),
                      "event_rows": len(events), "trajectory_dt_s_median": dt,
                      "trajectory_time_start_s": float(times[0]), "trajectory_time_end_s": float(times[-1]),
                      "trajectory_time_monotonic": bool(np.all(np.diff(times) > 0)),
                      "root_quaternion_max_norm_error": float(quat_errors.max()),
                      "root_xyz_finite": bool(np.isfinite(roots).all()),
                      "summary_first_apple_contact_s": summary_first,
                      "summary_first_apple_contact_matches_contact_pairs": summary_first == actual_first},
        "initial_state": {"seed": settings.get("seed"), "root_xyz_cm": initial.get("root_xyz_cm"),
                          "initial_yaw_rad": initial.get("yaw_rad"),
                          "initial_root_surface_gap_cm_computed_from_root_pose": float(root_gap[0]),
                          "producer_initial_root_to_apple_surface_gap_cm": initial.get("initial_root_to_apple_surface_gap_cm"),
                          "initial_heading_tangent": initial.get("initial_heading_tangent")},
        "fruit_geometry": {"center_flybody_cm": fruit.tolist(), "sphere_radius_cm": radius,
                           "fruit_geom_contact_active": settings["fruit"].get("fruit_geom_contact_active"),
                           "physical_model": "Recorded giant_apple MuJoCo sphere collider; review replay draws its configured sphere geometry."},
        "root_surface_gap_cm": {"definition": "Euclidean distance from recorded root xyz to configured fruit-sphere center minus configured radius; root is a point, not whole-body clearance.",
                                 "min": float(root_gap.min()), "max": float(root_gap.max()),
                                 "time_min_s": float(times[int(np.argmin(root_gap))]),
                                 "first_at_or_below_2cm_s": (float(times[int(np.flatnonzero(root_gap <= 2.0)[0])]) if np.any(root_gap <= 2.0) else None),
                                 "first_at_or_below_0cm_s": (float(times[int(np.flatnonzero(root_gap <= 0.0)[0])]) if np.any(root_gap <= 0.0) else None)},
        "whole_body_surface_gap_cm": {"min": float(wb_gap.min()), "time_min_s": float(times[int(np.argmin(wb_gap))]),
                                       "first_at_or_below_2cm_s": (float(times[int(np.flatnonzero(wb_gap <= 2.0)[0])]) if np.any(wb_gap <= 2.0) else None),
                                       "first_at_or_below_0cm_s": (float(times[int(np.flatnonzero(wb_gap <= 0.0)[0])]) if np.any(wb_gap <= 0.0) else None)},
        "contact_analysis": {"actual_mujoco_apple_contact_recorded": bool(contact.any()),
                             "first_contact_time_s": float(times[first_fruit_contact_idx]) if first_fruit_contact_idx is not None else None,
                             "unique_contacting_geom_names": pair_names,
                             "first_tarsal_contact_s": float(times[first_tarsal_idx]) if first_tarsal_idx is not None else None,
                             "tarsal_contact_intervals": tarsal_intervals,
                             "tarsal_contact_sample_fraction": float(tarsal_contact.mean()),
                             "tarsal_contact_total_occupancy_s": total_tarsal_occupancy,
                             "tarsal_contact_max_continuous_occupancy_s": max_tarsal_occupancy,
                             "sustained_tarsal_contact_at_least_100ms": bool(max_tarsal_occupancy >= 0.1),
                             "proboscis_or_mouth_geom_contact": bool(proboscis_contact.any()),
                             "proboscis_or_mouth_contact_intervals": intervals(times, proboscis_contact),
                             "landing_state_time_s": landing_time,
                             "landing_after_tarsal_contact": (landing_time is not None and first_tarsal_idx is not None and
                                                                abs(landing_time - float(times[first_tarsal_idx])) <= 0.02),
                             "actual_contact_pairs_sampled_at_trajectory_rate": True},
        "mouth_gap_cm": {"min": float(mouth_gap.min()), "time_min_s": float(times[int(np.argmin(mouth_gap))]),
                          "first_at_or_below_2cm_s": (float(times[int(np.flatnonzero(mouth_gap <= 2.0)[0])]) if np.any(mouth_gap <= 2.0) else None),
                          "first_at_or_below_0cm_s": (float(times[int(np.flatnonzero(mouth_gap <= 0.0)[0])]) if np.any(mouth_gap <= 0.0) else None)},
        "feeding_conjunction": {"come_state_transition_s": come_time,
                                "descansa_state_transition_s": descanso_events[0]["time_s"] if descanso_events else None,
                                "gustatory_gusto_input_first_s": float(brain[gusto_rows[0][0]]["sim_time_s"]) if gusto_rows else None,
                                "gustatory_gusto_input_sample_count": len(gusto_rows),
                                "gustatory_input_rate_example_hz": (json.loads(gusto_rows[0][1].get("input_rates_hz_json", "{}" )).get("gusto")
                                                                     if gusto_rows else None),
                                "mouth_geom_contact_any_time": bool(proboscis_contact.any()),
                                "mouth_gap_reaches_contact": bool(np.any(mouth_gap <= 0.0)),
                                "validated_physical_feeding": bool(come_time is not None and proboscis_contact.any() and np.any(mouth_gap <= 0.0)),
                                "interpretation": ("COME state and physical proboscis/fruit contact were both recorded." if come_time is not None and proboscis_contact.any() and np.any(mouth_gap <= 0.0)
                                                   else "COME state occurred without recorded mouth/proboscis geom contact; feeding is not physically validated. The run records taste gated by any apple geom contact, so leg/abdomen contact can precede the COME state." )},
        "brain_and_yaw": {"brain_source": settings.get("brain", {}).get("source"),
                           "online_upstream_cerebro": settings.get("brain", {}).get("online_upstream_Cerebro"),
                           "yaw_policy": settings.get("brain", {}).get("yaw"),
                           "off_policy": settings.get("brain", {}).get("off"),
                           "brain_input_keys_first_row": json.loads(brain[0]["ordered_input_keys_json"]),
                           "input_rate_examples": {"first_row": json.loads(brain[0].get("input_rates_hz_json", "{}")),
                                                   "first_gusto_row": (json.loads(brain[gusto_idx].get("input_rates_hz_json", "{}"))
                                                                       if (gusto_idx := next((i for i, r in enumerate(brain)
                                                                                              if "gusto" in json.loads(r["ordered_input_keys_json"])), None)) is not None else None)},
                           "provided_orn_l_hz_min_max": [min(float(r["supplied_orn_L_hz"]) for r in brain), max(float(r["supplied_orn_L_hz"]) for r in brain)],
                           "provided_orn_r_hz_min_max": [min(float(r["supplied_orn_R_hz"]) for r in brain), max(float(r["supplied_orn_R_hz"]) for r in brain)],
                           "brain_turn_output_rad_s_min_max": [min(float(r["cb_giro_cerebral_K200_rad_s"]) for r in brain), max(float(r["cb_giro_cerebral_K200_rad_s"]) for r in brain)],
                           "state_mode_changes": [{"time_s": float(times[i]), "from": mode_rows[i-1], "to": mode_rows[i]}
                                                  for i in range(1, len(mode_rows)) if mode_rows[i] != mode_rows[i-1]]},
        "events": events,
        "video_source": {"path": str((folder / "videos/final/vida_de_mosca.mp4").relative_to(ROOT)).replace("\\", "/"),
                         "frame_map_path": str(video_map_path.relative_to(ROOT)).replace("\\", "/"),
                         "frame_map_rows": len(video_map),
                         "decode_verified": verify_decode(folder / "videos/final/vida_de_mosca.mp4"),
                         "description": "Native 3D room scene recording from the signal trial. Its camera framing does not include the fly; the measured root/quaternion replay is the primary close view."},
    }


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf"
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def render_geom_frame(data: dict[str, Any], index: int, condition: str, width: int, height: int) -> Image.Image:
    trajectory = data["_trajectory"]
    times = data["_times"]
    roots = data["_roots"]
    fruit = data["_fruit"]
    radius = data["_radius"]
    row = trajectory[index]
    t = float(times[index])
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")
    # Configured collision geometry, with real configured center and radius.
    u = np.linspace(0, 2 * np.pi, 32)
    v = np.linspace(0, np.pi, 18)
    xs = fruit[0] + radius * np.outer(np.cos(u), np.sin(v))
    ys = fruit[1] + radius * np.outer(np.sin(u), np.sin(v))
    zs = fruit[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(xs, ys, zs, color="#e8493f", alpha=0.38, linewidth=0, shade=True)
    ax.plot_wireframe(xs[:, ::3], ys[:, ::3], zs[:, ::3], color="#9c2823", alpha=0.15, linewidth=0.4)
    # Prior root samples are all recorded; show the last 1.5 s for local motion.
    start = max(0, int(np.searchsorted(times, t - 1.5)))
    ax.plot(roots[start:index + 1, 0], roots[start:index + 1, 1], roots[start:index + 1, 2],
            color="#1673aa", linewidth=2.2, alpha=0.9)
    root = roots[index]
    ax.scatter(*root, color="#0b6aa2", s=80, depthshade=False, label="Recorded root")
    direction = quat_x_axis(row)
    # A short direction indicator encodes the recorded quaternion; line length is display scale only.
    ax.quiver(*root, *(direction * 12.0), color="#073d5d", linewidth=2.6, arrow_length_ratio=0.25)
    to_fruit = fruit - root
    center_distance = float(np.linalg.norm(to_fruit))
    if center_distance > 1e-9:
        surface = fruit - to_fruit / center_distance * radius
        ax.plot([root[0], surface[0]], [root[1], surface[1]], [root[2], surface[2]],
                color="#e39a1c", linewidth=2.0, linestyle="--")
    gap = center_distance - radius
    span = radius + 18
    for setter, center in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), fruit):
        setter(center - span, center + span)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=24, azim=-56)
    ax.set_xlabel("x (cm)", labelpad=2)
    ax.set_ylabel("y (cm)", labelpad=2)
    ax.set_zlabel("z (cm)", labelpad=2)
    ax.tick_params(labelsize=7, pad=0)
    ax.set_title("Recorded root pose around configured fruit collider", fontsize=10, pad=4)
    ax.text2D(0.03, 0.96, f"{condition.upper()}  |  t={t:.3f} s  |  mode={row.get('mode','?')}",
              transform=ax.transAxes, fontsize=9, color="#17242e")
    ax.text2D(0.03, 0.91, f"root-to-fruit surface gap {gap:+.3f} cm  |  body gap {float(row['whole_body_surface_gap_cm']):+.3f} cm",
              transform=ax.transAxes, fontsize=8, color="#17242e")
    ax.text2D(0.03, 0.87, f"mouth gap {float(row['mouth_surface_gap_cm']):.3f} cm  |  tarsal gap {float(row['tarsal_surface_gap_cm']):+.3f} cm",
              transform=ax.transAxes, fontsize=8, color="#17242e")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.92)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return Image.fromarray(image)


def native_frames(path: Path) -> list[np.ndarray]:
    reader = imageio.get_reader(path)
    frames = [np.asarray(frame)[..., :3] for frame in reader]
    reader.close()
    return frames


def make_review(condition: str, analysis: dict[str, Any]) -> dict[str, Any]:
    folder = REPORT / condition
    trajectory = read_csv(folder / "trajectory.csv")
    times = np.array([float(row["sim_time_s"]) for row in trajectory])
    roots = np.vstack([pose_xyz(row) for row in trajectory])
    settings = analysis["settings"]
    fruit = np.array(settings["fruit"]["center_flybody_cm"], dtype=float)
    radius = float(settings["fruit"]["radius_cm"])
    room = native_frames(folder / "videos/final/vida_de_mosca.mp4")
    video_map = read_csv(folder / "videos" / "final" / "frame_trajectory_map.csv")
    if len(room) != len(video_map) or len(room) < 2:
        raise ValueError(f"native video/map frame count mismatch for {condition}: {len(room)} / {len(video_map)}")
    duration = float(times[-1] - times[0])
    nframes = round(duration * FPS) + 1
    review_times = np.linspace(times[0], times[-1], nframes)
    indices = np.searchsorted(times, review_times).clip(0, len(times) - 1)
    prior = np.maximum(0, indices - 1)
    indices = np.where(abs(times[prior] - review_times) <= abs(times[indices] - review_times), prior, indices)
    native_times = np.array([float(row["sim_time_s"]) for row in video_map])
    native_indices = np.abs(native_times[:, None] - review_times[None, :]).argmin(axis=0)
    data = {"_trajectory": trajectory, "_times": times, "_roots": roots, "_fruit": fruit, "_radius": radius}
    width, height = 1440, 810
    out_path = folder / "review.mp4"
    tmp_path = folder / "review-libx264.mp4"
    writer = imageio.get_writer(tmp_path, fps=FPS, codec="libx264", quality=8,
                                macro_block_size=1, ffmpeg_log_level="error")
    for frame_idx, (traj_idx, native_idx) in enumerate(zip(indices, native_indices)):
        native = Image.fromarray(room[int(native_idx)])
        native = ImageEnhance.Brightness(native).enhance(1.25)
        native.thumbnail((390, 390), Image.Resampling.LANCZOS)
        composite = Image.new("RGB", (width, height), BG)
        draw = ImageDraw.Draw(composite)
        draw.rectangle((0, 0, width, 48), fill=(235, 241, 245))
        draw.text((18, 11), f"GIANT FRUIT {condition.upper()} — recorded run review", font=font(18, True), fill=INK)
        draw.text((18, 61), "Native room overview", font=font(14, True), fill=INK)
        room_x, room_y = 20, 90
        composite.paste(native, (room_x + (390 - native.width) // 2, room_y + (390 - native.height) // 2))
        draw.rectangle((room_x, room_y, room_x + 390, room_y + 390), outline=(168, 180, 188), width=2)
        draw.text((20, 492), "Original camera framing; fly is off-frame in this source view.", font=font(12), fill=(91, 69, 42))
        draw.text((20, 522), f"Source video frame {int(native_idx) + 1}/{len(room)}; {len(room)} frames decoded.", font=font(11), fill=(62, 75, 83))
        draw.text((20, 555), "Root point + attitude only; no limb motion is inferred.", font=font(11), fill=(62, 75, 83))
        landing = analysis["contact_analysis"]["landing_state_time_s"]
        landing_label = f"ATERRIZA {landing:.3f}s" if landing is not None else "no ATERRIZA"
        come = analysis["feeding_conjunction"]["come_state_transition_s"]
        come_label = f"COME {come:.3f}s" if come is not None else "no COME"
        dwell = analysis["contact_analysis"]["tarsal_contact_max_continuous_occupancy_s"]
        draw.text((20, 588), f"{landing_label}; longest tarsal contact {dwell:.3f}s", font=font(11), fill=(62, 75, 83))
        draw.text((20, 621), f"{come_label}; physical mouth contact: {'yes' if analysis['contact_analysis']['proboscis_or_mouth_geom_contact'] else 'no'}",
                  font=font(11), fill=(62, 75, 83))
        draw.text((20, 654), "3D arrow is quaternion +X direction (12 cm display scale); dashed line is computed surface gap.",
                  font=font(10), fill=(62, 75, 83))
        draw.text((20, 681), "Root surface-gap threshold: 2 cm.", font=font(10), fill=(62, 75, 83))
        # The trial ran for 8 s; native video is 81 samples at 25 fps (2.5x playback).
        geom = render_geom_frame(data, int(traj_idx), condition, 980, 704)
        composite.paste(geom, (440, 54))
        row = trajectory[int(traj_idx)]
        t = float(times[int(traj_idx)])
        mode = row.get("mode", "?")
        root_gap = float(np.linalg.norm(roots[int(traj_idx)] - fruit) - radius)
        yaw = float(row["yaw_rad"])
        contact_text = "MOUTH CONTACT: NO" if not analysis["contact_analysis"]["proboscis_or_mouth_geom_contact"] else "MOUTH CONTACT: YES"
        feed = analysis["feeding_conjunction"]
        summary = (f"t={t:.3f} s    mode={mode}    yaw={yaw:+.3f} rad    root surface gap={root_gap:+.3f} cm    "
                   f"mouth gap={float(row['mouth_surface_gap_cm']):.3f} cm    {contact_text}")
        draw.rectangle((0, 780, width, 810), fill=(235, 241, 245))
        draw.text((18, 785), summary, font=font(13, True), fill=INK)
        writer.append_data(np.asarray(composite))
    writer.close()
    final_encoder = "libx264"
    ffmpeg = shutil.which("ffmpeg")
    encode_log = ""
    if ffmpeg:
        result = subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(tmp_path), "-c:v", "h264_nvenc",
                                 "-preset", "p5", "-cq", "22", "-pix_fmt", "yuv420p", str(out_path)],
                                capture_output=True, text=True)
        if result.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
            final_encoder = "h264_nvenc"
            tmp_path.unlink()
        else:
            encode_log = (result.stderr or "NVENC unavailable")[-2000:]
            tmp_path.replace(out_path)
    else:
        tmp_path.replace(out_path)
        encode_log = "ffmpeg CLI not on PATH; imageio libx264 output retained."
    return {"path": str(out_path.relative_to(ROOT)).replace("\\", "/"), "frames": nframes,
            "fps": FPS, "video_duration_s": nframes / FPS, "native_source_frames_decoded": len(room),
            "native_frame_map_used": True,
            "trajectory_source_rows": len(trajectory), "review_geometry": "recorded root xyz/quaternion + configured fruit collider only",
            "native_video_panel": "source trial recording; original framing misses fly; no resynthesis",
            "encoder": final_encoder, "nvenc_error_if_fallback": encode_log,
            "decode_verified": verify_decode(out_path), "sha256": sha256(out_path)}


def verify_decode(path: Path) -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe must be available for full video verification")
    decode = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"],
                            capture_output=True, text=True)
    probe = subprocess.run([ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
                            "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames",
                            "-of", "json", str(path)], capture_output=True, text=True)
    if decode.returncode != 0 or probe.returncode != 0:
        raise RuntimeError(f"full decode failed for {path}: {decode.stderr[-1200:]}")
    streams = json.loads(probe.stdout)["streams"]
    if not streams or int(streams[0].get("nb_read_frames", 0)) < 2:
        raise RuntimeError(f"ffprobe did not decode all review frames: {path}")
    return {**streams[0], "ffmpeg_full_decode_exit_code": decode.returncode,
            "ffprobe_exit_code": probe.returncode, "decode_errors": decode.stderr.strip()}


def pair_checks(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    on = results["on"]
    off = results["off"]
    a = on["settings"]
    b = off["settings"]
    ai = a.get("initial", {})
    bi = b.get("initial", {})
    on_brain = read_csv(REPORT / "on" / "brain_input.csv")
    off_brain = read_csv(REPORT / "off" / "brain_input.csv")
    on_traj_start = read_csv(REPORT / "on" / "trajectory.csv")[0]
    off_traj_start = read_csv(REPORT / "off" / "trajectory.csv")[0]
    on_xyz = pose_xyz(on_traj_start)
    off_xyz = pose_xyz(off_traj_start)
    on_q = np.array([float(on_traj_start[f"quat_{c}"]) for c in "wxyz"])
    off_q = np.array([float(off_traj_start[f"quat_{c}"]) for c in "wxyz"])
    orientation_delta_deg = math.degrees(2 * math.acos(float(np.clip(abs(np.dot(on_q, off_q)), -1.0, 1.0))))
    common = min(len(on_brain), len(off_brain))
    on_keys = [json.loads(r["ordered_input_keys_json"]) for r in on_brain[:common]]
    off_keys = [json.loads(r["ordered_input_keys_json"]) for r in off_brain[:common]]
    full_key_mismatches = [i for i in range(common) if on_keys[i] != off_keys[i]]
    orn_key_order_matched = all([key for key in on_keys[i] if key.startswith("orn_")] ==
                                [key for key in off_keys[i] if key.startswith("orn_")] for i in range(common))
    gusto_on_rows = [i for i, keys in enumerate(on_keys) if "gusto" in keys]
    gusto_off_rows = [i for i, keys in enumerate(off_keys) if "gusto" in keys]
    yaw_gap = [abs(float(on_brain[i]["cb_giro_cerebral_K200_rad_s"]) -
                   float(off_brain[i]["cb_giro_cerebral_K200_rad_s"])) for i in range(common)]
    orn_on_max = max(max(float(r["supplied_orn_L_hz"]), float(r["supplied_orn_R_hz"])) for r in on_brain)
    orn_off_max = max(max(float(r["supplied_orn_L_hz"]), float(r["supplied_orn_R_hz"])) for r in off_brain)
    settings_diff = {key: {"on": a.get(key), "off": b.get(key)} for key in sorted(set(a) | set(b)
                     ) if a.get(key) != b.get(key)}
    runner_path = ROOT / "experiments" / "bedroom_giant_fruit_pair.py"
    runner_lines = runner_path.read_text(encoding="utf-8").splitlines()
    yaw_override_lines = [{"line": i + 1, "text": line.strip()} for i, line in enumerate(runner_lines)
                          if "yaw_cmd = float(np.clip(cb.giro_cerebral(K_GIRO_AIRE)" in line or
                          "yaw_cmd = float(np.clip(cb.giro_cerebral(K_GIRO_AIRE), -2.5, 2.5))\")" in line]
    return {"conditions": ["on", "off"],
            "paired_initial_conditions": {"seed_equal": a.get("seed") == b.get("seed"),
                                           "root_xyz_equal": ai.get("root_xyz_cm") == bi.get("root_xyz_cm"),
                                           "yaw_equal": ai.get("yaw_rad") == bi.get("yaw_rad"),
                                           "fruit_geometry_equal": a.get("fruit") == b.get("fruit"),
                                           "scene_equal": a.get("scene") == b.get("scene"),
                                           "recorded_first_pose_xyz_delta_cm": float(np.linalg.norm(on_xyz - off_xyz)),
                                           "recorded_first_pose_xyz_delta_components_cm": (on_xyz - off_xyz).tolist(),
                                           "recorded_first_pose_orientation_delta_deg": orientation_delta_deg,
                                           "yaw_command_tape_input_present": False,
                                           "yaw_command_source": "recorded cb_giro_cerebral_K200_rad_s from online Cerebro; paired runner removes fixed upstream fallback",
                                           "all_ordered_brain_input_keys_match": not full_key_mismatches,
                                           "all_key_mismatch_row_count": len(full_key_mismatches),
                                           "first_full_key_mismatch_s": (float(on_brain[full_key_mismatches[0]]["sim_time_s"]) if full_key_mismatches else None),
                                           "shared_orn_key_order_matches_all_rows": orn_key_order_matched,
                                           "gusto_input_rows": {"on": len(gusto_on_rows), "off": len(gusto_off_rows)},
                                           "first_gusto_input_s": {"on": (float(on_brain[gusto_on_rows[0]]["sim_time_s"]) if gusto_on_rows else None),
                                                                    "off": (float(off_brain[gusto_off_rows[0]]["sim_time_s"]) if gusto_off_rows else None)},
                                           "brain_input_rows_compared": common,
                                           "supplied_orn_max_hz": {"on": orn_on_max, "off": orn_off_max},
                                           "brain_turn_output_max_abs_difference_rad_s": max(yaw_gap) if yaw_gap else None,
                                           "brain_turn_output_rms_difference_rad_s": float(np.sqrt(np.mean(np.square(yaw_gap))) if yaw_gap else 0.0)},
            "yaw_source_audit": {"runner_source": str(runner_path.relative_to(ROOT)).replace("\\", "/"),
                                 "runtime_yaw_override_lines": yaw_override_lines,
                                 "hard_coded_no_odor_yaw_fallback_removed": bool(yaw_override_lines),
                                 "interpretation": "The paired runner patches out the upstream fixed 1.2 rad/s no-odor fallback so both conditions call cerebro.giro_cerebral(K_GIRO_AIRE), including when supplied fruit ORNs are zero. No yaw command tape is an input."},
            "changes_between_settings": settings_diff,
            "per_condition": {condition: {k: v for k, v in results[condition].items()
                                            if k not in ("settings", "video_source")} for condition in CONDITIONS},
            "interpretation": "Use the per-condition contact and gap evidence below. A neural COME/DESCANSA transition alone is not physical feeding; mouth/proboscis geom contact must also be recorded."}


def main() -> None:
    results = {condition: analyze(condition) for condition in CONDITIONS}
    pair = pair_checks(results)
    for condition in CONDITIONS:
        analysis = results[condition]
        analysis["paired_comparison"] = pair
        analysis["review_video"] = make_review(condition, analysis)
        out = REPORT / condition / "comparison.json"
        out.write_text(json.dumps(analysis, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({condition: {"comparison": f"reports/bedroom-giant-fruit-01/{condition}/comparison.json",
                                  "review": results[condition].get("review_video"),
                                  "root_gap_min_cm": results[condition]["root_surface_gap_cm"]["min"],
                                  "come_s": results[condition]["feeding_conjunction"]["come_state_transition_s"],
                                  "mouth_contact": results[condition]["feeding_conjunction"]["mouth_geom_contact_any_time"],
                                  "validated_physical_feeding": results[condition]["feeding_conjunction"]["validated_physical_feeding"]}
                     for condition in CONDITIONS}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
