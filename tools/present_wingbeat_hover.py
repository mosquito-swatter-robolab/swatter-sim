"""Render a mosquito wingbeat-hover trial as a readable simulation-data movie.

The movie contains only values recorded in the trial CSV: body height against
simulation time, and the two wing angle traces zoomed to the first three
recorded wingbeat cycles. No 3D view, interpolation or substitute animation is
generated, and no measurement is invented: every number on screen is read from
a named CSV column, in the unit that column name declares.

Columns are resolved from the trial's own header. ``--time`` and ``--height``
are required; wing angle columns are auto-detected (``--wing-left`` /
``--wing-right`` override the choice) so the presenter keeps working while
``tools/wingbeat_hover.py`` is still changing its export.

Usage
-----
    python tools/present_wingbeat_hover.py trial.csv review.mp4 \
        --time sim_time_s --height z_m

    python tools/present_wingbeat_hover.py trial.csv review.mp4 \
        --time sim_time_s --height z_m \
        --wing-left wing_L_stroke_rad --wing-right wing_R_stroke_rad

Encoding goes through an ffmpeg raw-frame pipe using NVIDIA ``h264_nvenc``;
``libx264`` is used only if NVENC is unavailable, and the encoder actually used
is printed to the log.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
import statistics
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1600, 900
FPS = 25
MIN_PLAYBACK_S = 6.0
BACKGROUND = (247, 248, 249)
PANEL = (253, 253, 253)
INK = (28, 37, 47)
MUTED = (92, 101, 110)
GRID = (229, 233, 237)
AXIS = (176, 184, 192)
HEIGHT_COLOR = (33, 105, 172)
LEFT_COLOR = (196, 72, 44)
RIGHT_COLOR = (33, 105, 172)
CONTACT_COLOR = (198, 54, 54)

# Column-name evidence used only to pick which recorded traces to draw.
WING_MARKERS = ("wing",)
ANGLE_MARKERS = ("stroke", "flap", "angle", "theta", "phi", "sweep")
CONTACT_MARKERS = ("contact", "touch", "collision")
UNIT_SUFFIXES = ("deg", "rad", "mm", "cm", "m")


# ---------------------------------------------------------------- CSV reading


def column_unit(name: str) -> str:
    """Return the unit declared by a column name, e.g. ``z_cm`` -> ``cm``."""
    lowered = name.lower()
    for rate, unit in (("_rad_s", "rad/s"), ("_deg_s", "deg/s")):
        if lowered.endswith(rate):
            return unit
    for unit in ("deg", "rad", "mm", "cm", "ms", "m", "s"):
        if lowered.endswith("_" + unit):
            return unit
    return ""


def _tokens(name: str) -> list[str]:
    return [part for part in re.split(r"[^a-z0-9]+", name.lower()) if part]


def _side(name: str) -> str:
    lowered = name.lower()
    tokens = _tokens(lowered)
    if "left" in lowered or "l" in tokens or any(t.endswith("l") and t.startswith("wing") for t in tokens):
        return "left"
    if "right" in lowered or "r" in tokens or any(t.endswith("r") and t.startswith("wing") for t in tokens):
        return "right"
    return ""


def _angle_rank(name: str) -> int:
    lowered = name.lower()
    for rank, marker in enumerate(ANGLE_MARKERS):
        if marker in lowered:
            return rank
    return len(ANGLE_MARKERS)


def find_wing_columns(fieldnames: list[str]) -> tuple[str | None, str | None, str]:
    """Pick the two recorded wing angle columns from the header alone.

    Preference is stroke/flap/angle over other wing channels, because that is
    the flapping trace the trial's wingbeat schedule drives. The choice is
    reported so the movie caption can name the exact columns used.
    """
    candidates = [name for name in fieldnames
                  if any(m in name.lower() for m in WING_MARKERS)
                  and any(m in name.lower() for m in ANGLE_MARKERS)]
    if not candidates:
        return None, None, "no wing angle column in header"
    left = [n for n in candidates if _side(n) == "left"]
    right = [n for n in candidates if _side(n) == "right"]
    if not left and not right and len(candidates) == 2:
        # Unlabelled pair: keep header order, but say so.
        return candidates[0], candidates[1], "wing columns chosen by header order (no left/right marker)"
    left.sort(key=lambda n: (_angle_rank(n), n))
    right.sort(key=lambda n: (_angle_rank(n), n))
    chosen_left = left[0] if left else None
    chosen_right = right[0] if right else None
    if chosen_left and chosen_right:
        note = "wing columns auto-detected"
        if len(left) > 1 or len(right) > 1:
            note += " (highest-ranked angle channel per side)"
        return chosen_left, chosen_right, note
    return chosen_left, chosen_right, "only one wing side found in header"


def read_trial(path: Path, time_col: str, height_col: str,
               wing_left: str | None, wing_right: str | None, time_scale: float):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        needed = [c for c in (time_col, height_col, wing_left, wing_right) if c]
        missing = [c for c in needed if c not in fieldnames]
        if missing:
            raise SystemExit(
                f"{path} has no column(s) {', '.join(missing)}.\n"
                f"available columns: {', '.join(fieldnames)}")

        rows: list[dict[str, float | None]] = []
        skipped = 0
        for raw in reader:
            try:
                time_s = float(raw[time_col])
                height = float(raw[height_col])
            except (TypeError, ValueError):
                skipped += 1
                continue
            if not (math.isfinite(time_s) and math.isfinite(height)):
                skipped += 1
                continue
            record: dict[str, float | None] = {"t": time_s * time_scale, "h": height}
            for key, column in (("wl", wing_left), ("wr", wing_right)):
                value = None
                if column:
                    try:
                        parsed = float(raw[column])
                        value = parsed if math.isfinite(parsed) else None
                    except (TypeError, ValueError):
                        value = None
                record[key] = value
            rows.append(record)

    if not rows:
        raise SystemExit(f"no usable samples in {path}")
    for previous, current in zip(rows, rows[1:]):
        if current["t"] < previous["t"]:
            raise SystemExit(
                f"{path} time column {time_col!r} is not monotonic "
                f"({previous['t']} -> {current['t']}); refusing to reorder recorded data")
    if rows[-1]["t"] <= rows[0]["t"]:
        raise SystemExit(f"{path} time column {time_col!r} does not advance")
    return rows, fieldnames, skipped


# ------------------------------------------------------------ cycle detection


def upward_crossings(times: list[float], values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    crossings: list[float] = []
    previous = values[0] - mean
    for index in range(1, len(values)):
        current = values[index] - mean
        if previous < 0.0 <= current and current != previous:
            fraction = -previous / (current - previous)
            crossings.append(times[index - 1] + fraction * (times[index] - times[index - 1]))
        previous = current
    return crossings


def zoom_window(times: list[float], values: list[float], cycles: int = 3):
    """Return (start, end, note) for the first ``cycles`` recorded wingbeats."""
    span = max(values) - min(values)
    if span <= 0.0 or len(times) < 3:
        return times[0], times[-1], "wing signal is flat; whole record shown"
    crossings = upward_crossings(times, values)
    if len(crossings) < 2:
        return times[0], times[-1], "fewer than one full cycle recorded"
    diffs = [b - a for a, b in zip(crossings[:4], crossings[1:5]) if b > a]
    if not diffs:
        return times[0], times[-1], "cycle period could not be measured"
    period = statistics.median(diffs)
    start = crossings[0]
    end = start + cycles * period
    note = f"first {cycles} cycles of {period * 1e3:.3f} ms"
    if end > times[-1]:
        end = times[-1]
        available = (end - start) / period if period > 0 else 0.0
        note = f"only {available:.2f} cycle(s) recorded before the trial ended"
    return start, end, note


# ---------------------------------------------------------------- formatting


def fmt_value(value: float, unit: str) -> str:
    text = f"{value:.4g}"
    return f"{text} {unit}".strip()


def fmt_time(seconds: float, span: float) -> str:
    if span < 0.5:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.3f} s"


def nice_ticks(low: float, high: float, target: int = 6):
    if not (high > low):
        high = low + 1.0
    raw = (high - low) / max(1, target)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = 10 * magnitude
    for multiplier in (1.0, 2.0, 2.5, 5.0, 10.0):
        if multiplier * magnitude >= raw:
            step = multiplier * magnitude
            break
    first = math.ceil(low / step) * step
    ticks = []
    value = first
    while value <= high + step * 1e-9:
        ticks.append(round(value, 12))
        value += step
    return ticks, step


def decimate(points: list[tuple[float, float]], limit: int = 4000):
    if len(points) <= limit:
        return points
    stride = math.ceil(len(points) / limit)
    kept = points[::stride]
    if kept[-1] != points[-1]:
        kept.append(points[-1])
    return kept


def load_font(size: int, bold: bool = False):
    names = ("C:/Windows/Fonts/arialbd.ttf",) if bold else ("C:/Windows/Fonts/arial.ttf",)
    for candidate in names + ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def dashed_vline(draw, x: float, top: float, bottom: float, fill, width: int = 2,
                 dash: int = 8, gap: int = 6):
    y = top
    while y < bottom:
        draw.line((x, y, x, min(y + dash, bottom)), fill=fill, width=width)
        y += dash + gap


# ------------------------------------------------------------------- drawing


class Frame:
    """Static pieces shared by every rendered frame."""

    def __init__(self, rows, fieldnames, time_col, height_col, wing_left, wing_right,
                 wing_note, skipped, source, contact, time_unit: str):
        self.rows = rows
        self.time_col = time_col
        self.height_col = height_col
        self.wing_left = wing_left
        self.wing_right = wing_right
        self.wing_note = wing_note
        self.skipped = skipped
        self.source = source
        self.contact = contact
        self.time_unit = time_unit
        self.height_unit = column_unit(height_col)
        self.wing_unit = column_unit(wing_left or wing_right or "")
        self.t0 = rows[0]["t"]
        self.t1 = rows[-1]["t"]
        self.duration = max(self.t1 - self.t0, 1e-9)
        self.times = [r["t"] for r in rows]
        self.heights = [r["h"] for r in rows]

        low = min(0.0, min(self.heights))
        high = max(0.0, max(self.heights))
        span = high - low
        if span <= 0.0:
            span = max(abs(high), 1e-9)
        self.height_ylim = (low - span * 0.12, high + span * 0.12)

        self.wing_points = {}
        for key, column in (("wl", wing_left), ("wr", wing_right)):
            if column:
                self.wing_points[key] = [(r["t"], r[key]) for r in rows if r[key] is not None]

        usable = [(key, series) for key, series in self.wing_points.items() if len(series) >= 3]
        if usable:
            key, series = max(usable, key=lambda item: max(p[1] for p in item[1])
                              - min(p[1] for p in item[1]))
            self.zoom = zoom_window([p[0] for p in series], [p[1] for p in series])
        else:
            self.zoom = (self.t0, self.t1, "no usable wing angle samples")

    def wing_ylim(self):
        values = []
        for points in self.wing_points.values():
            values.extend(y for t, y in points if self.zoom[0] - 1e-12 <= t <= self.zoom[1] + 1e-12)
        if not values:
            return (0.0, 1.0)
        low, high = min(values), max(values)
        span = high - low
        if span <= 0.0:
            span = max(abs(high), 1e-9)
        return (low - span * 0.12, high + span * 0.12)

    def sample_at(self, time_s: float) -> int:
        best = 0
        for index, row in enumerate(self.rows):
            if row["t"] <= time_s + 1e-12:
                best = index
            else:
                break
        return best


def draw_panel(draw, rect, title, right_text, xlim, ylim, x_ticks, y_ticks,
               x_formatter, y_formatter, fonts):
    draw.rectangle(rect, fill=PANEL, outline=(198, 204, 210), width=2)
    draw.text((rect[0] + 18, rect[1] + 12), title, fill=INK, font=fonts["label"])
    if right_text:
        draw.text((rect[2] - 18, rect[1] + 12), right_text, fill=INK, font=fonts["label"], anchor="ra")
    plot = (rect[0] + 92, rect[1] + 52, rect[2] - 26, rect[3] - 46)
    for tick in y_ticks:
        y = plot[3] - (tick - ylim[0]) / (ylim[1] - ylim[0]) * (plot[3] - plot[1])
        draw.line((plot[0], y, plot[2], y), fill=GRID, width=1)
        draw.text((plot[0] - 10, y), y_formatter(tick), fill=MUTED, font=fonts["tiny"], anchor="rm")
    for tick in x_ticks:
        x = plot[0] + (tick - xlim[0]) / (xlim[1] - xlim[0]) * (plot[2] - plot[0])
        draw.line((x, plot[1], x, plot[3]), fill=GRID, width=1)
        draw.text((x, plot[3] + 8), x_formatter(tick), fill=MUTED, font=fonts["tiny"], anchor="ma")
    draw.rectangle(plot, outline=AXIS, width=1)
    return plot


def to_px(plot, xlim, ylim, x, y):
    px = plot[0] + (x - xlim[0]) / (xlim[1] - xlim[0]) * (plot[2] - plot[0])
    py = plot[3] - (y - ylim[0]) / (ylim[1] - ylim[0]) * (plot[3] - plot[1])
    return px, py


def render(frame: Frame, time_s: float, slowdown: float, encoder: str) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    fonts = {"title": load_font(27, True), "label": load_font(19), "body": load_font(17),
             "tiny": load_font(14)}

    draw.text((40, 16), "MOSQUITO WINGBEAT HOVER  —  RECORDED SIMULATION DATA",
              fill=INK, font=fonts["title"])
    draw.text((40, 52),
              f"source: {frame.source}   |   height = {frame.height_col}"
              f"{' (' + frame.height_unit + ')' if frame.height_unit else ' (column units)'}"
              f"   |   time = {frame.time_col} ({frame.time_unit})",
              fill=MUTED, font=fonts["tiny"])
    wing_caption = frame.wing_note
    if frame.wing_left or frame.wing_right:
        wing_caption = "wings = " + " / ".join(c for c in (frame.wing_left, frame.wing_right) if c)
    draw.text((40, 71), f"{wing_caption}"
              + (f"   |   {frame.skipped} unusable row(s) skipped" if frame.skipped else ""),
              fill=MUTED, font=fonts["tiny"])

    draw.text((WIDTH - 40, 18),
              f"SIM t = {fmt_time(time_s - frame.t0, frame.duration)} / "
              f"{fmt_time(frame.duration, frame.duration)}",
              fill=INK, font=fonts["label"], anchor="ra")
    speed = f"{slowdown:.2f}x slower than real time" if slowdown > 1.001 else "1x real time"
    draw.text((WIDTH - 40, 46), speed, fill=MUTED, font=fonts["tiny"], anchor="ra")
    draw.text((WIDTH - 40, 66), f"encoder: {encoder}   |   {FPS} fps",
              fill=MUTED, font=fonts["tiny"], anchor="ra")

    index = frame.sample_at(time_s)
    current = frame.rows[index]
    height_unit = frame.height_unit or "column units"
    height_now = fmt_value(current["h"], height_unit)

    # --- body height against time (full trial) -----------------------------
    has_wings = any(frame.wing_points.values())
    height_rect = (40, 98, WIDTH - 40, 806 if not has_wings else 470)
    xlim = (frame.t0, frame.t1)
    ylim = frame.height_ylim
    x_ticks, _ = nice_ticks(xlim[0], xlim[1], 8)
    y_ticks, _ = nice_ticks(ylim[0], ylim[1], 6)
    plot = draw_panel(
        draw, height_rect,
        f"BODY HEIGHT vs TIME  (recorded {height_unit}; ground = 0)",
        f"now: {height_now}",
        xlim, ylim, x_ticks, y_ticks,
        lambda v: fmt_time(v, frame.duration),
        lambda v: f"{v:.4g}", fonts)

    if ylim[0] <= 0.0 <= ylim[1]:
        ground_y = to_px(plot, xlim, ylim, xlim[0], 0.0)[1]
        draw.line((plot[0], ground_y, plot[2], ground_y), fill=(150, 157, 164), width=1)

    points = decimate([to_px(plot, xlim, ylim, row["t"], row["h"]) for row in frame.rows])
    if len(points) > 1:
        draw.line(points, fill=HEIGHT_COLOR, width=3, joint="curve")

    contact = frame.contact
    if contact is not None and xlim[0] <= contact["time"] <= xlim[1]:
        cx = to_px(plot, xlim, ylim, contact["time"], 0.0)[0]
        dashed_vline(draw, cx, plot[1], plot[3], CONTACT_COLOR, width=2)
        cy = to_px(plot, xlim, ylim, contact["time"], contact["height"])[1]
        draw.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=CONTACT_COLOR, outline="white", width=2)
        label = f"first ground contact {fmt_time(contact['time'] - frame.t0, frame.duration)}"
        if cx > plot[2] - 250:
            draw.text((cx - 10, plot[1] + 6), label, fill=CONTACT_COLOR,
                      font=fonts["tiny"], anchor="ra")
        else:
            draw.text((cx + 10, plot[1] + 6), label, fill=CONTACT_COLOR, font=fonts["tiny"])

    marker_x = to_px(plot, xlim, ylim, current["t"], current["h"])[0]
    draw.line((marker_x, plot[1], marker_x, plot[3]), fill=(70, 78, 86), width=2)
    mx, my = to_px(plot, xlim, ylim, current["t"], current["h"])
    draw.ellipse((mx - 6, my - 6, mx + 6, my + 6), fill=HEIGHT_COLOR, outline="white", width=2)
    draw.text(((plot[0] + plot[2]) / 2, plot[3] + 26), f"sim time ({frame.time_unit})",
              fill=MUTED, font=fonts["tiny"], anchor="ma")

    # --- wing angles, first three cycles -----------------------------------
    wing_rect = (40, 482, WIDTH - 40, 806)
    zoom_start, zoom_end, zoom_note = frame.zoom
    if any(frame.wing_points.values()):
        wing_ylim = frame.wing_ylim()
        wing_unit = frame.wing_unit or "column units"
        x_ticks, _ = nice_ticks(zoom_start, zoom_end, 8)
        y_ticks, _ = nice_ticks(wing_ylim[0], wing_ylim[1], 6)
        now_text = []
        for key, column in (("wl", frame.wing_left), ("wr", frame.wing_right)):
            if column and current.get(key) is not None:
                now_text.append(f"{'L' if key == 'wl' else 'R'} {fmt_value(current[key], wing_unit)}")
        if zoom_start - 1e-12 <= current["t"] <= zoom_end + 1e-12:
            now_label = "now: " + ("   ".join(now_text) if now_text else "-")
        else:
            now_label = (f"now outside zoom ({fmt_time(zoom_start - frame.t0, frame.duration)}"
                         f"–{fmt_time(zoom_end - frame.t0, frame.duration)})")
        wing_title = ("WING ANGLES — FIRST 3 RECORDED CYCLES, ZOOMED"
                      if zoom_note.startswith("first 3")
                      else "WING ANGLES — RECORDED WINDOW, ZOOMED (3 cycles not available)")
        plot = draw_panel(
            draw, wing_rect,
            f"{wing_title}  ({wing_unit})",
            now_label,
            (zoom_start, zoom_end), wing_ylim, x_ticks, y_ticks,
            lambda v: fmt_time(v - zoom_start, zoom_end - zoom_start),
            lambda v: f"{v:.4g}", fonts)

        for key, column, color, name in (("wl", frame.wing_left, LEFT_COLOR, "L"),
                                         ("wr", frame.wing_right, RIGHT_COLOR, "R")):
            if not column:
                continue
            visible = [(t, y) for t, y in frame.wing_points.get(key, [])
                       if zoom_start - 1e-12 <= t <= zoom_end + 1e-12]
            if not visible:
                continue
            pts = decimate([to_px(plot, (zoom_start, zoom_end), wing_ylim, t, y)
                            for t, y in visible])
            if len(pts) > 1:
                draw.line(pts, fill=color, width=2, joint="curve")
            legend_x = plot[0] + 14 + (0 if key == "wl" else 230)
            draw.line((legend_x, plot[1] + 16, legend_x + 26, plot[1] + 16), fill=color, width=3)
            draw.text((legend_x + 32, plot[1] + 16), f"{name}: {column}",
                      fill=color, font=fonts["tiny"], anchor="lm")

        if zoom_start - 1e-12 <= current["t"] <= zoom_end + 1e-12:
            mx = to_px(plot, (zoom_start, zoom_end), wing_ylim, current["t"], 0.0)[0]
            draw.line((mx, plot[1], mx, plot[3]), fill=(70, 78, 86), width=2)
            for key in ("wl", "wr"):
                if frame.wing_left and key == "wl" and current.get("wl") is not None:
                    color = LEFT_COLOR
                elif frame.wing_right and key == "wr" and current.get("wr") is not None:
                    color = RIGHT_COLOR
                else:
                    continue
                px, py = to_px(plot, (zoom_start, zoom_end), wing_ylim,
                               current["t"], current[key])
                draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=color, outline="white", width=2)
        zoom_unit = "ms" if (zoom_end - zoom_start) < 0.5 else "s"
        draw.text(((plot[0] + plot[2]) / 2, plot[3] + 26),
                  f"sim time from zoom start ({zoom_unit})",
                  fill=MUTED, font=fonts["tiny"], anchor="ma")
    else:
        note = ("wing angle columns are named but hold no usable numeric samples"
                if (frame.wing_left or frame.wing_right) else
                "no wing angle column in the CSV header")
        draw.text((WIDTH - 40, 824), f"wing traces not drawn: {note}",
                  fill=MUTED, font=fonts["body"], anchor="ra")

    # --- footer ------------------------------------------------------------
    if contact is None:
        contact_text = "First ground contact: none recorded in this interval"
    else:
        contact_text = (f"First ground contact: {fmt_time(contact['time'] - frame.t0, frame.duration)}"
                        f"  ({contact['source']})")
    draw.text((40, 824), contact_text, fill=CONTACT_COLOR if contact else MUTED,
              font=fonts["body"])
    draw.text((40, 852),
              "Traces are recorded CSV values only; no 3D view, interpolation or substitute animation.",
              fill=MUTED, font=fonts["tiny"])
    draw.text((WIDTH - 40, 852),
              f"{frame.source}   |   {len(frame.rows)} rows",
              fill=MUTED, font=fonts["tiny"], anchor="ra")
    return canvas


# ------------------------------------------------------------------- encoding


def choose_encoder(ffmpeg: str) -> str:
    listed = subprocess.run([ffmpeg, "-hide_banner", "-encoders"],
                            capture_output=True, text=True).stdout
    return "h264_nvenc" if "h264_nvenc" in listed else "libx264"


def probe_video(ffmpeg: str, path: Path):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    result = subprocess.run(
        [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames,width,height,r_frame_rate",
         "-of", "default=noprint_wrappers=1", str(path)],
        capture_output=True, text=True)
    if result.returncode != 0:
        return None
    info = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            info[key] = value
    return info


def encode(frame: Frame, destination: Path, ffmpeg: str, encoder: str,
           frame_count: int, slowdown: float):
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
               "-an", "-c:v", encoder, "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(destination)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for index in range(frame_count):
            fraction = index / (frame_count - 1) if frame_count > 1 else 1.0
            time_s = frame.t0 + fraction * frame.duration
            image = render(frame, time_s, slowdown, encoder)
            process.stdin.write(image.tobytes())
    finally:
        process.stdin.close()
    error = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
    if process.wait() != 0:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg encode failed with {encoder}: {error.strip()}")
    return error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trial", type=Path, help="trial CSV exported by tools/wingbeat_hover.py")
    parser.add_argument("output", type=Path, help="destination mp4")
    parser.add_argument("--time", required=True, metavar="COLUMN",
                        help="simulation time column, e.g. sim_time_s")
    parser.add_argument("--height", required=True, metavar="COLUMN",
                        help="body height column, e.g. z_m or height_cm")
    parser.add_argument("--wing-left", metavar="COLUMN", default=None,
                        help="left wing angle column (default: auto-detect from header)")
    parser.add_argument("--wing-right", metavar="COLUMN", default=None,
                        help="right wing angle column (default: auto-detect from header)")
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--min-seconds", type=float, default=MIN_PLAYBACK_S,
                        help="minimum playback length in seconds (default 6)")
    args = parser.parse_args()

    if not args.trial.is_file():
        parser.error(f"missing trial CSV: {args.trial}")
    if args.output.suffix.lower() != ".mp4":
        parser.error("output must be an .mp4 path")

    # Resolve wing columns from the header before reading values.
    with args.trial.open("r", newline="", encoding="utf-8-sig") as handle:
        fieldnames = list(csv.DictReader(handle).fieldnames or [])
    if not fieldnames:
        parser.error(f"{args.trial} has no header row")

    wing_left, wing_right = args.wing_left, args.wing_right
    wing_note = "wing columns given on the command line"
    if wing_left is None and wing_right is None:
        wing_left, wing_right, wing_note = find_wing_columns(fieldnames)

    # Time base: the presenter works in seconds. A column that declares another
    # unit is converted explicitly and labelled; an unlabelled column is taken
    # as seconds and labelled as an assumption.
    declared = column_unit(args.time)
    if declared not in ("", "s", "ms"):
        raise SystemExit(f"time column {args.time!r} declares unit {declared!r}; "
                         "pass a column in seconds (or milliseconds)")
    time_scale = 1e-3 if declared == "ms" else 1.0
    time_label = {"s": "s", "ms": "s, converted from ms"}.get(declared, "s (assumed)")

    rows, fieldnames, skipped = read_trial(args.trial, args.time, args.height,
                                           wing_left, wing_right, time_scale)
    if len(rows) < 2:
        raise SystemExit("at least two usable samples are required")

    # First ground contact: recorded flag if the header has one, else the first
    # sample at which the recorded height reaches the ground plane (0).
    contact = None
    flag = next((n for n in fieldnames if any(m in n.lower() for m in CONTACT_MARKERS)), None)
    if flag is not None:
        with args.trial.open("r", newline="", encoding="utf-8-sig") as handle:
            for raw in csv.DictReader(handle):
                value = (raw.get(flag) or "").strip().lower()
                truthy = value in {"1", "1.0", "true", "yes", "y"}
                if not truthy:
                    try:
                        truthy = float(value) != 0.0
                    except ValueError:
                        truthy = False
                if truthy:
                    try:
                        contact_time = float(raw[args.time])
                        contact_height = float(raw[args.height])
                    except (TypeError, ValueError):
                        continue
                    contact = {"time": contact_time * time_scale, "height": contact_height,
                               "source": f"recorded flag {flag}"}
                    break
    if contact is None:
        for row in rows:
            if row["h"] <= 0.0:
                contact = {"time": row["t"], "height": row["h"],
                           "source": "first recorded sample with height <= 0"}
                break

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg was not found on PATH")
    encoder = choose_encoder(ffmpeg)

    frame_data = Frame(rows, fieldnames, args.time, args.height, wing_left, wing_right,
                       wing_note, skipped, args.trial.name, contact, time_label)
    duration = frame_data.duration
    playback = max(args.min_seconds, duration)
    frame_count = max(2, round(playback * args.fps))
    slowdown = playback / duration if duration > 0 else 1.0

    print(f"trial: {args.trial}")
    print(f"columns: time={args.time} height={args.height} "
          f"wings={wing_left or '-'} / {wing_right or '-'}  ({wing_note})")
    print(f"units: time={frame_data.time_unit or '?'} height={frame_data.height_unit or '?'} "
          f"wings={frame_data.wing_unit or '?'}")
    print(f"samples: {len(rows)} ({skipped} skipped)  sim span: {duration:.6g} s")
    print(f"zoom: {frame_data.zoom[0]:.6g} .. {frame_data.zoom[1]:.6g} s ({frame_data.zoom[2]})")
    if contact:
        print(f"first ground contact: {contact['time']:.6g} s ({contact['source']})")
    else:
        print("first ground contact: none recorded")
    print(f"encoder: {encoder}  {WIDTH}x{HEIGHT} @ {args.fps} fps  "
          f"{frame_count} frames  {playback:.2f} s playback ({slowdown:.2f}x slow)")

    try:
        encode(frame_data, args.output, ffmpeg, encoder, frame_count, slowdown)
    except RuntimeError as error:
        if encoder != "h264_nvenc":
            raise
        print(f"NVENC failed ({error}); retrying with libx264")
        encoder = "libx264"
        encode(frame_data, args.output, ffmpeg, encoder, frame_count, slowdown)

    info = probe_video(ffmpeg, args.output)
    if info:
        frames = info.get("nb_read_frames", "?")
        print(f"verified: {args.output}  {info.get('width')}x{info.get('height')}  "
              f"{frames} frames  {info.get('r_frame_rate')} fps")
        if frames.isdigit() and int(frames) != frame_count:
            raise SystemExit(f"frame count mismatch: {frames} != {frame_count}")
    else:
        print(f"wrote {args.output} (ffprobe unavailable; frame count not verified)")
    print(f"video: {args.output}")


if __name__ == "__main__":
    main()
