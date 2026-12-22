"""Add a bright bedroom/path review panel to an existing public FlyBody trial.

The original ``videos/final/vida_de_mosca.mp4`` is preserved. The postprocessor
uses one trajectory row per control tick; upstream video frame n is recorded at
control tick n * 50 (``FRAME_CADA = 50``), so the matching pose row is n * 50.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[1]
CONTROL_TICKS_PER_FRAME = 50
FPS = 25
PANEL_WIDTH = 640


def _read_trajectory(path: Path):
    rows = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append({key: float(row[key]) for key in (
                "sim_time_s", "x_cm", "y_cm", "z_cm", "distance_to_target_3d_cm")}
                | {"mode": row.get("mode", "")})
    if not rows:
        raise ValueError(f"trajectory has no samples: {path}")
    return rows


def _equal_scale_transform(rect, xlim, ylim):
    left, top, right, bottom = rect
    sx = (right - left) / (xlim[1] - xlim[0])
    sy = (bottom - top) / (ylim[1] - ylim[0])
    scale = min(sx, sy)
    used_w = (xlim[1] - xlim[0]) * scale
    used_h = (ylim[1] - ylim[0]) * scale
    ox = left + ((right - left) - used_w) / 2
    oy = top + ((bottom - top) - used_h) / 2

    def xy(x, y):
        return (ox + (x - xlim[0]) * scale,
                oy + used_h - (y - ylim[0]) * scale)
    return xy


def _draw_floorplan(draw, rows, active, width, height, condition, first_entry, compact=False):
    bg = (246, 247, 248)
    draw.rectangle((0, 0, width, height), fill=bg)
    if compact:
        draw.text((8, 4), "BRIGHT BEDROOM OVERVIEW", fill=(25, 35, 45))
        rect = (12, 22, width - 8, height - 8)
    else:
        entry_text = f"{first_entry:.2f} s" if first_entry is not None else "not reached"
        draw.text((18, 8), f"TRIAL {condition.upper()}  |  first target entry: {entry_text}",
                  fill=(25, 35, 45))
        draw.text((18, 25), "BEDROOM PLAN  |  room x = FlyBody x + 110 cm",
                  fill=(25, 35, 45))
        rect = (35, 49, width - 18, height - 18)
    xlim, ylim = (-80.0, 190.0), (-142.0, 152.0)
    xy = _equal_scale_transform(rect, xlim, ylim)

    # Room axes use the bed center as x=0; FlyBody points map with x+110.
    bed_a, bed_b = xy(-67.5, 70), xy(67.5, -120)
    draw.rounded_rectangle((*bed_a, *bed_b), radius=8, fill=(205, 211, 219),
                           outline=(89, 101, 116), width=2)
    draw.text(xy(-56, 51), "BED", fill=(64, 73, 84))
    pillow_a, pillow_b = xy(-42, -62), xy(42, -110)
    draw.rounded_rectangle((*pillow_a, *pillow_b), radius=11,
                           fill=(232, 234, 237), outline=(138, 145, 153), width=2)
    draw.text(xy(-16, -81), "PILLOW", fill=(86, 92, 99))

    # Banana tip and second-food odor target share room coordinate (134,-5).
    banana_points = [xy(134 + dx, -5 + dy) for dx, dy in (
        (0.0, 0.0), (0.9, -0.1), (2.0, -0.16), (3.2, -0.15), (4.4, 0.0), (5.2, 0.12))]
    draw.line(banana_points, fill=(218, 163, 12), width=7, joint="curve")
    target = xy(134, -5)
    draw.ellipse((target[0] - 6, target[1] - 6, target[0] + 6, target[1] + 6),
                 fill=(208, 57, 65), outline="white", width=2)
    draw.text((target[0] + 8, target[1] - 8), "odor target", fill=(145, 34, 42))

    # Active FlyBody pose/path in the same room coordinate frame.
    prefix = rows[:active + 1:CONTROL_TICKS_PER_FRAME]
    if not prefix or prefix[-1] is not rows[active]:
        prefix.append(rows[active])
    trail = [xy(row["x_cm"] + 110.0, row["y_cm"]) for row in prefix]
    if len(trail) > 1:
        draw.line(trail, fill=(34, 122, 190), width=3, joint="curve")
    fly = trail[-1]
    draw.ellipse((fly[0] - 6, fly[1] - 6, fly[0] + 6, fly[1] + 6),
                 fill=(25, 94, 173), outline="white", width=2)
    if not compact:
        draw.text((18, height - 15), "blue: actual flight path   red: odor target   gold: scene banana",
                  fill=(46, 57, 68))


def _draw_local_path(draw, rows, active, rect, ImageDraw):
    left, top, right, bottom = rect
    draw.rectangle(rect, fill=(251, 252, 253), outline=(190, 197, 204), width=1)
    draw.text((left + 8, top + 5), "ROOM XY PATH (cm; FlyBody x + 110)", fill=(28, 37, 47))
    inner = (left + 35, top + 28, right - 12, bottom - 23)
    prefix = rows[:active + 1:CONTROL_TICKS_PER_FRAME]
    if not prefix or prefix[-1] is not rows[active]:
        prefix.append(rows[active])
    xs = [r["x_cm"] + 110.0 for r in prefix] + [134.0, 115.0]
    ys = [r["y_cm"] for r in prefix] + [-5.0, 1.5]
    xlo, xhi = min(xs), max(xs)
    ylo, yhi = min(ys), max(ys)
    xpad = max(4.0, (xhi - xlo) * 0.12)
    ypad = max(4.0, (yhi - ylo) * 0.12)
    xlim, ylim = (xlo - xpad, xhi + xpad), (ylo - ypad, yhi + ypad)
    xy = _equal_scale_transform(inner, xlim, ylim)
    draw.rectangle(inner, outline=(215, 220, 225), width=1)
    target = xy(134.0, -5.0)
    first = xy(115.0, 1.5)
    draw.ellipse((target[0] - 5, target[1] - 5, target[0] + 5, target[1] + 5),
                 fill=(202, 52, 59))
    draw.text((target[0] + 5, target[1] - 11), "target", fill=(139, 30, 37))
    draw.ellipse((first[0] - 4, first[1] - 4, first[0] + 4, first[1] + 4),
                 fill=(221, 162, 15))
    path = [xy(r["x_cm"] + 110.0, r["y_cm"]) for r in prefix]
    if len(path) > 1:
        draw.line(path, fill=(34, 122, 190), width=3, joint="curve")
    pos = path[-1]
    draw.ellipse((pos[0] - 5, pos[1] - 5, pos[0] + 5, pos[1] + 5),
                 fill=(25, 94, 173), outline="white", width=1)


def _draw_distance(draw, rows, active, rect, duration, max_d):
    left, top, right, bottom = rect
    draw.rectangle(rect, fill=(251, 252, 253), outline=(190, 197, 204), width=1)
    now = rows[active]
    draw.text((left + 8, top + 5),
              f"t = {now['sim_time_s']:.2f} s     3D distance to target = {now['distance_to_target_3d_cm']:.2f} cm",
              fill=(28, 37, 47))
    plot = (left + 35, top + 27, right - 12, bottom - 17)
    draw.rectangle(plot, outline=(215, 220, 225), width=1)
    upto = rows[:active + 1:CONTROL_TICKS_PER_FRAME]
    if not upto or upto[-1] is not now:
        upto.append(now)

    def point(r):
        x = plot[0] + r["sim_time_s"] / duration * (plot[2] - plot[0])
        y = plot[3] - min(r["distance_to_target_3d_cm"], max_d) / max_d * (plot[3] - plot[1])
        return (x, y)
    pts = [point(r) for r in upto]
    if len(pts) > 1:
        draw.line(pts, fill=(34, 122, 190), width=2)
    current = pts[-1]
    draw.ellipse((current[0] - 4, current[1] - 4, current[0] + 4, current[1] + 4),
                 fill=(208, 57, 65))
    threshold_y = plot[3] - min(2.0, max_d) / max_d * (plot[3] - plot[1])
    draw.line((plot[0], threshold_y, plot[2], threshold_y), fill=(200, 94, 81), width=1)


def _make_panel(rows, active, Image, ImageDraw, duration, max_distance, condition, first_entry):
    panel = Image.new("RGB", (PANEL_WIDTH, 720), (246, 247, 248))
    draw = ImageDraw.Draw(panel)
    _draw_floorplan(draw, rows, active, PANEL_WIDTH, 360, condition, first_entry)
    _draw_local_path(draw, rows, active, (12, 371, PANEL_WIDTH - 12, 566), ImageDraw)
    _draw_distance(draw, rows, active, (12, 574, PANEL_WIDTH - 12, 712),
                   duration, max(2.0, max_distance))
    return panel


def _make_bright_inset(rows, active, Image, ImageDraw, condition, first_entry):
    inset = Image.new("RGB", (240, 180), (246, 247, 248))
    _draw_floorplan(ImageDraw.Draw(inset), rows, active, 240, 180,
                    condition, first_entry, compact=True)
    ImageDraw.Draw(inset).rectangle((0, 0, 239, 179), outline=(255, 255, 255), width=2)
    return inset


def _compose_video(source: Path, destination: Path, rows, imageio, Image, ImageDraw, numpy,
                   duration: float, max_distance: float, condition: str,
                   first_entry, codec: str):
    reader = imageio.get_reader(str(source))
    writer = None
    try:
        writer = imageio.get_writer(str(destination), fps=FPS, codec=codec)
        for frame_index, frame in enumerate(reader):
            trajectory_index = min(frame_index * CONTROL_TICKS_PER_FRAME, len(rows) - 1)
            panel = _make_panel(rows, trajectory_index, Image, ImageDraw, duration,
                                max_distance, condition, first_entry)
            main_view = Image.fromarray(frame)
            # Replace the old black top-right inset with a bright room-frame view.
            inset = _make_bright_inset(rows, trajectory_index, Image, ImageDraw,
                                       condition, first_entry)
            inset_w = min(240, main_view.width // 3)
            inset_h = min(180, main_view.height // 4)
            inset = inset.resize((inset_w, inset_h), Image.Resampling.LANCZOS)
            main_view.paste(inset, (main_view.width - inset_w - 12, 12))
            writer.append_data(numpy.concatenate((numpy.asarray(main_view), numpy.asarray(panel)), axis=1))
        writer.close()
        writer = None
    finally:
        reader.close()
        if writer is not None:
            writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, type=Path,
                        help="completed fruit or co2 trial directory")
    args = parser.parse_args()
    trial = args.trial.resolve()
    source = trial / "videos" / "final" / "vida_de_mosca.mp4"
    trajectory = trial / "trajectory.csv"
    destination = trial / "review.mp4"
    if not source.is_file():
        parser.error(f"missing original movie: {source}")
    if not trajectory.is_file():
        parser.error(f"missing trajectory CSV: {trajectory}")
    if source.resolve() == destination.resolve():
        parser.error("review output must not replace the original movie")
    trajectory_rows = _read_trajectory(trajectory)
    summary_path = trial / "summary.json"
    settings_path = trial / "settings.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.is_file() else {}
    condition = str(summary.get("mode") or settings.get("mode") or trial.name)
    first_entry = summary.get("first_target_entry_2cm_after_flight_start_s")
    first_entry = float(first_entry) if first_entry is not None else None

    import imageio
    import numpy as np
    from PIL import Image, ImageDraw

    # The upstream loop renders frame 0 at tick 0 and then every 50 control
    # ticks. Verify this correspondence against the actual exported trajectory.
    if len(trajectory_rows) < CONTROL_TICKS_PER_FRAME:
        raise ValueError("trajectory is shorter than one 50-tick video interval")
    for sample_index in (0, 1, 50, min(1000, len(trajectory_rows) - 1)):
        expected_s = sample_index * 0.0002
        if abs(trajectory_rows[sample_index]["sim_time_s"] - expected_s) > 1e-8:
            raise ValueError("trajectory timestamps do not match the upstream 0.2 ms control tick")
    codec = "h264_nvenc"
    duration = max(trajectory_rows[-1]["sim_time_s"], 1e-9)
    max_distance = max(row["distance_to_target_3d_cm"] for row in trajectory_rows)
    try:
        _compose_video(source, destination, trajectory_rows, imageio, Image, ImageDraw, np,
                       duration, max_distance, condition, first_entry, codec)
    except Exception as error:
        destination.unlink(missing_ok=True)
        codec = "libx264"
        print(f"NVENC encode failed ({error}); retrying with libx264", flush=True)
        _compose_video(source, destination, trajectory_rows, imageio, Image, ImageDraw, np,
                       duration, max_distance, condition, first_entry, codec)
    print(f"Review video: {destination}", flush=True)
    print(f"Frames use trajectory row n*{CONTROL_TICKS_PER_FRAME}; fps={FPS}; encoder={codec}", flush=True)


if __name__ == "__main__":
    main()
