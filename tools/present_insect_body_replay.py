"""Create a synchronized, readable fly/mosquito body replay comparison.

Inputs are the actual 25 fps close-up movies and 100 Hz trajectory CSVs under
``reports/bedroom-body-replay-01/{fly,mosquito}``. The paired render keeps a
shared time base, XY scale, and commanded-yaw-rate readout.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps


PROJECT = Path(__file__).resolve().parents[1]
TRIAL = PROJECT / "reports" / "bedroom-body-replay-01"
FPS = 25
SLOWDOWN = 5  # one logical 25 fps frame repeated five times: 0.2x review speed
WIDTH, HEIGHT = 1280, 960
VIDEO_HEIGHT = 480
PLOT_TOP, PLOT_BOTTOM = 530, 870
COLORS = {"fly": (31, 112, 190), "mosquito": (208, 92, 47)}
BG = (247, 248, 249)
INK = (30, 39, 49)


def read_rows(path: Path) -> list[dict[str, float]]:
    required = {"sim_time_s", "cmd_yaw_rate_rad_s", "x_m", "y_m", "yaw_rad"}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        rows = [{key: float(row[key]) for key in required} for row in reader]
    if not rows:
        raise ValueError(f"trajectory is empty: {path}")
    return rows


def decode_video(path: Path) -> tuple[list[Image.Image], int, int]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to decode the source movies")
    probe = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True
    )
    metadata = probe.stderr
    import re
    match = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", metadata)
    if not match:
        raise RuntimeError(f"could not read video dimensions from {path}")
    width, height = map(int, match.groups())
    proc = subprocess.Popen(
        [ffmpeg, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    frame_size = width * height * 3
    frames = []
    while True:
        raw = proc.stdout.read(frame_size)
        if not raw:
            break
        if len(raw) != frame_size:
            proc.kill()
            raise RuntimeError(f"truncated frame while decoding {path}")
        frames.append(Image.frombytes("RGB", (width, height), raw))
    error = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg decode failed for {path}: {error}")
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return frames, width, height


def pale_connected_dark_sky(image: Image.Image) -> Image.Image:
    """Replace near-black regions connected to image borders with a pale gray."""
    image = image.convert("RGB")
    # The source renderer uses a black sky. Flood fill only from dark border
    # pixels, so dark body details that do not touch the crop boundary survive.
    from PIL import ImageDraw as ID
    w, h = image.size
    seeds = {(x, y) for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))}
    for x in range(0, w, max(1, w // 80)):
        seeds.add((x, 0)); seeds.add((x, h - 1))
    for y in range(0, h, max(1, h // 60)):
        seeds.add((0, y)); seeds.add((w - 1, y))
    for xy in seeds:
        if max(image.getpixel(xy)) < 62:
            ID.floodfill(image, xy, (235, 238, 241), thresh=35)
    # The rendered floor is blue-black. Neutralize only clearly blue-dominant
    # pixels, keeping checker contrast while lifting the physical background.
    red, green, blue = image.split()
    blue_over_green = ImageChops.subtract(blue, green).point(lambda value: 255 if value >= 15 else 0)
    green_over_red = ImageChops.subtract(green, red).point(lambda value: 255 if value >= 15 else 0)
    blue_floor = ImageChops.multiply(blue_over_green, green_over_red)
    gray = ImageOps.grayscale(image).point(lambda value: min(245, 205 + round(value * 0.20)))
    image = Image.composite(gray.convert("RGB"), image, blue_floor)
    return image


def font(size: int) -> ImageFont.ImageFont:
    candidates = ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def unwrap_yaws(rows: list[dict[str, float]]) -> list[float]:
    result = [rows[0]["yaw_rad"]]
    for row in rows[1:]:
        delta = (row["yaw_rad"] - rows[len(result) - 1]["yaw_rad"] + math.pi) % (2 * math.pi) - math.pi
        result.append(result[-1] + delta)
    return result


def common_bounds(series: dict[str, list[dict[str, float]]]):
    xs = [row["x_m"] for rows in series.values() for row in rows]
    ys = [row["y_m"] for rows in series.values() for row in rows]
    xpad = max(0.04, (max(xs) - min(xs)) * 0.08)
    ypad = max(0.04, (max(ys) - min(ys)) * 0.08)
    # Enforce equal meter-to-pixel scale within the shared plotting rectangle.
    xlo, xhi = min(xs) - xpad, max(xs) + xpad
    ylo, yhi = min(ys) - ypad, max(ys) + ypad
    plot_w, plot_h = WIDTH - 150, PLOT_BOTTOM - PLOT_TOP - 44
    scale = min(plot_w / max(xhi - xlo, 1e-6), plot_h / max(yhi - ylo, 1e-6))
    cx, cy = (xlo + xhi) / 2, (ylo + yhi) / 2
    half_w, half_h = plot_w / scale / 2, plot_h / scale / 2
    return cx - half_w, cx + half_w, cy - half_h, cy + half_h


def xy_pixel(x: float, y: float, bounds):
    xlo, xhi, ylo, yhi = bounds
    left, top, right, bottom = 86, PLOT_TOP + 40, WIDTH - 36, PLOT_BOTTOM - 6
    px = left + (x - xlo) / (xhi - xlo) * (right - left)
    py = bottom - (y - ylo) / (yhi - ylo) * (bottom - top)
    return px, py


def compose_frame(index: int, fly_frames, mosquito_frames, fly_rows, mosquito_rows,
                  fly_yaw, mosquito_yaw, bounds, duration: float,
                  ground_contact_time: float | None) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(canvas)
    title = font(24); label = font(18); small = font(15)
    frame_f = fly_frames[min(index, len(fly_frames) - 1)]
    frame_m = mosquito_frames[min(index, len(mosquito_frames) - 1)]
    tile_w, tile_h = WIDTH // 2, VIDEO_HEIGHT
    for n, (name, src) in enumerate((("FlyBody", frame_f), ("Mosquito engineering surrogate", frame_m))):
        tile = pale_connected_dark_sky(src)
        tile.thumbnail((tile_w - 20, tile_h - 54), Image.Resampling.LANCZOS)
        x0 = n * tile_w + (tile_w - tile.width) // 2
        y0 = 43 + (tile_h - 54 - tile.height) // 2
        canvas.paste(tile, (x0, y0))
        draw.text((n * tile_w + 18, 10), name, fill=INK, font=title)
        draw.rectangle((n * tile_w + 8, 38, (n + 1) * tile_w - 8, VIDEO_HEIGHT - 4), outline=(196, 202, 208), width=2)
    draw.text((WIDTH - 205, 14), "0.2x SLOW REVIEW", fill=(70, 77, 85), font=small)

    frame_time = index / FPS
    i_f = min(round(frame_time * 100), len(fly_rows) - 1)
    i_m = min(round(frame_time * 100), len(mosquito_rows) - 1)
    draw.text((18, 490), f"SIM t = {frame_time:.2f} s", fill=INK, font=title)
    draw.text((WIDTH // 2, 493), f"Common commanded yaw rate  {fly_rows[i_f]['cmd_yaw_rate_rad_s']:+.3f} rad/s",
              fill=(87, 65, 31), font=label)
    contact_idx = (min(math.ceil(ground_contact_time * 100), len(mosquito_rows) - 1)
                   if ground_contact_time is not None else None)
    contact_yaw_idx = (min(math.floor(ground_contact_time * 100), len(mosquito_rows) - 1)
                       if ground_contact_time is not None else None)
    if ground_contact_time is None:
        contact_status = "Mosquito: no ground contact in recorded interval"
    elif frame_time + 1e-9 >= ground_contact_time:
        contact_status = f"Mosquito: GROUND CONTACT at {ground_contact_time:.4f} s — airborne heading hidden after impact"
    else:
        contact_status = f"Mosquito: airborne; ground contact at {ground_contact_time:.4f} s"
    draw.text((18, PLOT_TOP + 2), "ACTUAL XY TRAJECTORY (m; equal scale)  |  arrows show airborne heading",
              fill=INK, font=label)
    draw.text((18, PLOT_TOP + 23), contact_status, fill=(119, 63, 42), font=small)
    plot = (86, PLOT_TOP + 40, WIDTH - 36, PLOT_BOTTOM - 6)
    draw.rectangle(plot, fill=(253, 253, 253), outline=(186, 194, 202), width=2)
    for name, rows, yaws in (("fly", fly_rows, fly_yaw), ("mosquito", mosquito_rows, mosquito_yaw)):
        color = COLORS[name]
        upto = min(round(frame_time * 100), len(rows) - 1)
        step = max(1, upto // 500)
        points = [xy_pixel(rows[j]["x_m"], rows[j]["y_m"], bounds) for j in range(0, upto + 1, step)]
        current = xy_pixel(rows[upto]["x_m"], rows[upto]["y_m"], bounds)
        if not points or points[-1] != current:
            points.append(current)
        if len(points) > 1:
            draw.line(points, fill=color, width=4, joint="curve")
        yaw_upto = upto
        airborne = not (name == "mosquito" and contact_idx is not None and upto >= contact_idx)
        if name == "mosquito" and contact_idx is not None:
            yaw_upto = min(upto, contact_yaw_idx)
        if airborne:
            angle = yaws[yaw_upto]
            length = 23
            tip = current[0] + length * math.cos(angle), current[1] - length * math.sin(angle)
            draw.line((current, tip), fill=color, width=4)
            draw.polygon((tip, (tip[0] - 8 * math.cos(angle - 0.55), tip[1] + 8 * math.sin(angle - 0.55)),
                          (tip[0] - 8 * math.cos(angle + 0.55), tip[1] + 8 * math.sin(angle + 0.55))), fill=color)
        draw.ellipse((current[0] - 7, current[1] - 7, current[0] + 7, current[1] + 7), fill=color, outline="white", width=2)
        yaw_label = ("yaw at last pre-contact sample (frozen)" if name == "mosquito" and
                     contact_idx is not None and upto >= contact_idx else "actual cumulative yaw")
        draw.text((18 if name == "fly" else WIDTH // 2, 886),
                  f"{name}: {yaw_label} {yaws[yaw_upto]:+.3f} rad ({math.degrees(yaws[yaw_upto]):+.1f}°)",
                  fill=color, font=label)
    draw.text((18, 925), "Both XY plots share one meter scale. Mosquito body is an engineering surrogate, not a biological model.",
              fill=(69, 76, 84), font=small)
    draw.text((WIDTH - 150, 490), f"/ {duration:.2f} s", fill=(80, 87, 94), font=small)
    return canvas


def main() -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg was not found on PATH")
    series = {}
    movies = {}
    summaries = {}
    for name in ("fly", "mosquito"):
        folder = TRIAL / name
        csv_path, video_path = folder / "trajectory.csv", folder / "close.mp4"
        summary_path = folder / "summary.json"
        if not csv_path.is_file() or not video_path.is_file() or not summary_path.is_file():
            raise SystemExit(f"waiting for both inputs under {folder}")
        series[name] = read_rows(csv_path)
        movies[name], _, _ = decode_video(video_path)
        with summary_path.open("r", encoding="utf-8") as handle:
            summaries[name] = json.load(handle)
    if len(movies["fly"]) != len(movies["mosquito"]):
        raise SystemExit("paired videos have different frame counts; synchronization cannot be assumed")
    expected_rows = (len(movies["fly"]) - 1) * 4 + 1
    if len(series["fly"]) < expected_rows or len(series["mosquito"]) < expected_rows:
        raise SystemExit(f"trajectory shorter than video cadence requires ({expected_rows} rows)")
    for frame_index in range(len(movies["fly"])):
        row_index = frame_index * 4
        fly_row, mosquito_row = series["fly"][row_index], series["mosquito"][row_index]
        expected_time = frame_index / FPS
        if abs(fly_row["sim_time_s"] - expected_time) > 1e-5:
            raise SystemExit(f"trajectory time does not match source video frame {frame_index}")
        if abs(fly_row["sim_time_s"] - mosquito_row["sim_time_s"]) > 1e-5:
            raise SystemExit(f"trajectory timestamps differ at video frame {frame_index}")
        if abs(fly_row["cmd_yaw_rate_rad_s"] - mosquito_row["cmd_yaw_rate_rad_s"]) > 1e-5:
            raise SystemExit(f"commanded yaw rates differ at video frame {frame_index}")
    duration = (len(movies["fly"]) - 1) / FPS
    bounds = common_bounds(series)
    yaw = {name: unwrap_yaws(series[name]) for name in series}
    contact = summaries["mosquito"].get("first_ground_contact")
    contact_time = float(contact["time_s"]) if isinstance(contact, dict) else None
    destination = TRIAL / "comparison.mp4"
    encoder = "h264_nvenc"
    encoders = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if "h264_nvenc" not in encoders:
        encoder = "libx264"
    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
               "-an", "-c:v", encoder, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for i in range(len(movies["fly"])):
            frame = compose_frame(i, movies["fly"], movies["mosquito"], series["fly"], series["mosquito"],
                                  yaw["fly"], yaw["mosquito"], bounds, duration, contact_time)
            for _ in range(SLOWDOWN):
                process.stdin.write(frame.tobytes())
    finally:
        process.stdin.close()
    error = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg encode failed using {encoder}: {error}")
    # Decode the finished artifact once to confirm it is readable and complete.
    verified, _, _ = decode_video(destination)
    expected_output_frames = len(movies["fly"]) * SLOWDOWN
    if len(verified) != expected_output_frames:
        raise RuntimeError(f"output frame count mismatch: {len(verified)} != {expected_output_frames}")
    playback_duration = expected_output_frames / FPS
    print(f"wrote {destination} ({len(verified)} frames, {duration:.2f} s simulation, "
          f"{playback_duration:.2f} s playback at 0.2x, {encoder})")


if __name__ == "__main__":
    main()
