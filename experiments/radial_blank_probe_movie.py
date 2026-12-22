"""Render archived radial blank-screen probes as neural activity movies.

This renderer only reads the twelve fixed-pose probe JSON files. It never
constructs a connectome or advances a simulation.

Usage: python experiments/radial_blank_probe_movie.py --all
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "radial-blank" / "screen"
VIDEO_DIR = OUT / "videos"
SEEDS = (19, 31, 43)
CONDITIONS = ("left", "right", "blank", "equal")
FPS = 10
W, H = 1600, 900
BG = (250, 251, 253)
PANEL = (255, 255, 255)
INK = (31, 41, 55)
MUTED = (100, 116, 139)
GRID = (222, 228, 236)
BLUE = (37, 99, 235)
ORANGE = (234, 88, 12)
L_COLORS = ((37, 99, 235), (147, 51, 234), (8, 145, 178), (22, 163, 74),
            (202, 138, 4), (219, 39, 119), (79, 70, 229), (13, 148, 136))

FONT_PATHS = (
    Path("C:/Windows/Fonts/segoeui.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
)


def _font(size: int) -> ImageFont.ImageFont:
    for path in FONT_PATHS:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


F_TITLE = _font(31)
F_SUBTITLE = _font(18)
F_PANEL = _font(20)
F_LABEL = _font(14)
F_SMALL = _font(12)


def _load(seed: int, condition: str) -> tuple[Path, dict[str, Any]]:
    path = OUT / f"s{seed}-{condition}.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing probe result: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record.get("experiment") != "radial-blank-screen" or record.get("status") != "completed"
            or int(record.get("seed", -1)) != seed or record.get("condition") != condition):
        raise ValueError(f"invalid probe record: {path}")
    meta = record.get("metadata", {})
    if int(meta.get("bins", -1)) != 50 or abs(float(meta.get("dt_s", -1)) - 0.01) > 1e-12:
        raise ValueError(f"{path.name}: expected 50 recorded 10 ms bins")
    if meta.get("forced_dn_spikes") is not False or meta.get("robot") != "off":
        raise ValueError(f"{path.name}: probe was not a no-intervention recording")
    counts = record.get("per_type_per_side_mean_spikes_per_cell_per_bin", {})
    if len(record.get("rates_applied_hz_lr", [])) != 50 or not counts:
        raise ValueError(f"{path.name}: missing recorded rates or neural activity")
    return path, record


def _selected_types() -> list[str]:
    manifest = OUT / "frozen-selection.json"
    if not manifest.is_file():
        return []
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("status") != "frozen":
        return []
    return [str(name) for name in data.get("selected_types", [])]


def _series(record: dict[str, Any], names: list[str]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    grouped = record["per_type_per_side_mean_spikes_per_cell_per_bin"]
    result = []
    for name in names:
        value = grouped.get(name)
        if not isinstance(value, dict):
            continue
        left, right = value.get("left"), value.get("right")
        if left is None or right is None:
            continue
        l = np.asarray(left, dtype=float)
        r = np.asarray(right, dtype=float)
        if l.shape != (50,) or r.shape != (50,) or not np.isfinite(l).all() or not np.isfinite(r).all():
            raise ValueError(f"invalid per-bin values for {name}")
        result.append((name, l, r))
    return result


def _dashed(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], color: tuple[int, int, int], width: int = 3) -> None:
    for idx in range(len(points) - 1):
        if (idx // 2) % 2 == 0:
            draw.line((points[idx], points[idx + 1]), fill=color, width=width)


def _panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str,
           series: list[tuple[str, np.ndarray, np.ndarray]], index: int) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=14, fill=PANEL, outline=GRID, width=2)
    draw.text((x0 + 18, y0 + 12), title, font=F_PANEL, fill=INK)
    lx0, lx1 = x0 + 68, x1 - 18
    top, bottom = y0 + 56, y1 - 38
    ymax = max(0.2, max((float(max(np.max(a), np.max(b))) for _, a, b in series), default=0.0) * 1.12)
    for tick in np.linspace(0.0, ymax, 4):
        yy = bottom - float(tick) / ymax * (bottom - top)
        draw.line((lx0, yy, lx1, yy), fill=GRID, width=1)
        draw.text((lx0 - 8, yy - 8), f"{tick:.2g}", font=F_SMALL, fill=MUTED, anchor="rm")
    for tick_i, tick in enumerate((0.0, 0.25, 0.50)):
        xx = lx0 + tick / 0.50 * (lx1 - lx0)
        draw.line((xx, top, xx, bottom), fill=GRID, width=1)
        draw.text((xx, bottom + 9), f"{tick:.2f}s", font=F_SMALL, fill=MUTED, anchor="mt")
    draw.text((x0 + 12, top), "spikes\n/cell/bin", font=F_SMALL, fill=MUTED)
    for j, (name, left, right) in enumerate(series):
        color = L_COLORS[j % len(L_COLORS)]
        points_l = [(lx0, bottom)]
        points_r = [(lx0, bottom)]
        # Movie frame zero is the unspiked initial state. The first measured
        # count belongs to the 0.00–0.01 s bin and is drawn at its end (0.01 s).
        for bin_i in range(index):
            x = lx0 + ((bin_i + 1) / 50.0) * (lx1 - lx0)
            points_l.append((x, bottom - float(left[bin_i]) / ymax * (bottom - top)))
            points_r.append((x, bottom - float(right[bin_i]) / ymax * (bottom - top)))
        if len(points_l) > 1:
            draw.line(points_l, fill=color, width=3)
            _dashed(draw, points_r, color, 3)
        elif points_l:
            px, py = points_l[0]
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color)
            px, py = points_r[0]
            draw.rectangle((px - 3, py - 3, px + 3, py + 3), fill=color)
        # Compact per-panel legend with side-specific line style.
        row = j // 4
        col = j % 4
        lx = lx0 + col * ((lx1 - lx0) / 4)
        ly = y0 + 34 + row * 16
        draw.line((lx, ly + 6, lx + 14, ly + 6), fill=color, width=3)
        draw.text((lx + 18, ly), name, font=F_SMALL, fill=INK)
    # Live simulated-time cursor.
    cursor_x = lx0 + (index / 50.0) * (lx1 - lx0)
    draw.line((cursor_x, top, cursor_x, bottom), fill=(148, 163, 184), width=1)


def _frame(record: dict[str, Any], seed: int, condition: str, selected: list[str], index: int) -> Image.Image:
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    meta = record["metadata"]
    time_s = index * 0.01
    condition_label = {"left": "Left odor", "right": "Right odor", "blank": "Blank · no odor source",
                       "equal": "Equal odor · same mean on both sensors"}[condition]
    draw.text((46, 28), f"Radial blank screen · seed {seed} · {condition_label}", font=F_TITLE, fill=INK)
    blank_hz = meta.get("blank_rates_hz", [20.0, 20.0])
    blank_note = f"Blank control: 0/0 sensor → {float(blank_hz[0]):g} Hz basal input per side"
    draw.text((48, 72), f"Fixed 51 cm pose · {time_s:.2f} / 0.50 simulated seconds · {blank_note}",
              font=F_SUBTITLE, fill=MUTED)
    rate_index = max(0, index - 1)
    rates = np.asarray(record["rates_applied_hz_lr"], dtype=float)[rate_index]
    draw.text((48, 102), f"Current encoded input: L {rates[0]:.1f} Hz  ·  R {rates[1]:.1f} Hz  ·  10× slow playback",
              font=F_SUBTITLE, fill=MUTED)
    orn_names = list(meta.get("orn_types", []))
    pn_names = list(meta.get("pn_types_recorded", []))
    orn = _series(record, orn_names)
    pn = _series(record, pn_names)
    dn = _series(record, selected)
    _panel(draw, (44, 148, 1556, 390), "Measured ORNs · per-type bilateral means", orn, index)
    _panel(draw, (44, 410, 1556, 652), "Measured PNs · per-type bilateral means", pn, index)
    if dn:
        _panel(draw, (44, 672, 1556, 846), "Frozen candidate DN types · per-type bilateral means", dn, index)
    else:
        draw.rounded_rectangle((44, 672, 1556, 846), radius=14, fill=PANEL, outline=GRID, width=2)
        draw.text((64, 690), "Candidate DN activity", font=F_PANEL, fill=INK)
        draw.text((68, 744), "No frozen DN candidate is available; no DN pool was selected for this screen.",
                  font=F_SUBTITLE, fill=MUTED)
    draw.line((62, 868, 102, 868), fill=INK, width=4)
    draw.text((109, 858), "Left population (solid)", font=F_LABEL, fill=INK)
    _dashed(draw, [(300, 868), (338, 868)], INK, 4)
    draw.text((346, 858), "Right population (dashed)", font=F_LABEL, fill=INK)
    draw.text((W - 48, 858), "Recorded activity only · no forced spikes · robot off", font=F_LABEL,
              fill=MUTED, anchor="ra")
    return image


def _render(seed: int, condition: str, selected: list[str]) -> Path:
    import radial_blank_screen as screen

    source, record = _load(seed, condition)
    # Verify the archived probe's source path remains one of the hashed inputs
    # when a manifest is available, preventing accidental rendering of stale data.
    manifest_path = OUT / "frozen-selection.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest.get("probe_sha256", {}).get(source.name)
        if expected and expected != screen._sha256(source):
            raise ValueError(f"{source.name}: probe hash does not match frozen selection")
    selected_here = [name for name in selected if name in record["per_type_per_side_mean_spikes_per_cell_per_bin"]]
    output = VIDEO_DIR / f"s{seed}-{condition}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg is required to encode h264_nvenc video")
    temporary = output.with_name(f".{output.stem}.partial.mp4")
    temporary.unlink(missing_ok=True)
    command = [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{W}x{H}",
               "-r", str(FPS), "-i", "-", "-an", "-c:v", "h264_nvenc", "-preset", "p5",
               "-cq", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for index in range(51):
            process.stdin.write(_frame(record, seed, condition, selected_here, index).tobytes())
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        status = process.wait()
        if status != 0:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg h264_nvenc failed for {source.name}: {stderr.decode(errors='replace')[-1500:]}")
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg produced no output for {source.name}")
        temporary.replace(output)
    except Exception:
        if process.poll() is None:
            process.kill()
            process.wait()
        temporary.unlink(missing_ok=True)
        raise
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="render all 12 seed/condition records")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--condition", choices=CONDITIONS)
    args = parser.parse_args(argv)
    if args.all:
        targets = [(seed, condition) for seed in SEEDS for condition in CONDITIONS]
    elif args.seed is not None and args.condition is not None:
        targets = [(args.seed, args.condition)]
    else:
        parser.error("use --all or provide both --seed and --condition")
    selected = _selected_types()
    rendered = [_render(seed, condition, selected) for seed, condition in targets]
    for path in rendered:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
