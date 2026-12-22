"""Analyze and render frozen-pose banana masking replay evidence.

This utility consumes the prepared eye images and replay JSON written by
``fly_banana_replay.py``. It never runs the fly, brain, or renderer. The video
shows archived images and measured replay outputs on a bright canvas.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reports" / "fly-banana-replay"
FPS = 25
W, H = 1600, 1000
BG = (250, 251, 252)
INK = (34, 44, 55)
MUTED = (97, 108, 119)
GRID = (218, 224, 229)
BLUE = (35, 111, 190)
ORANGE = (218, 112, 40)
GREEN = (37, 142, 103)
PURPLE = (130, 82, 164)
ARMS = ("original_rgb", "moving_background", "static_background")
COMMAND_CHANGE_TOLERANCE = 1e-8
ARM_LABELS = {
    "original_rgb": "Original moving scene",
    "moving_background": "Both bananas masked · moving background",
    "static_background": "Static background",
}


def _font(size: int = 18, bold: bool = False):
    options = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
    ]
    for path in options:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def _validate_record(doc: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    if doc.get("status") != "complete":
        raise ValueError(f"{path}: replay is not marked complete")
    arms = doc.get("arms")
    if not isinstance(arms, dict) or not set(ARMS).issubset(arms):
        raise ValueError(f"{path}: expected arms {ARMS}")
    expected = None
    for arm in ARMS:
        arm_doc = arms[arm]
        if not isinstance(arm_doc, dict) or not isinstance(arm_doc.get("steps"), list):
            raise ValueError(f"{path}: {arm} must contain a steps array")
        rows = arm_doc["steps"]
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{path}: empty replay arm {arm}")
        if expected is None:
            expected = len(rows)
        if len(rows) != expected:
            raise ValueError(f"{path}: replay arm lengths differ")
        for i, row in enumerate(rows):
            if int(row.get("step", -1)) != i + 1:
                raise ValueError(f"{path}: {arm} step sequence is not 1-based 10 ms bins")
            if abs(float(row.get("t_s", math.nan)) - (i + 1) * .01) > 1e-8:
                raise ValueError(f"{path}: {arm} timestamps are not aligned to 10 ms bins")
            if not isinstance(row.get("dn_type_mean_spikes_per_cell"), dict):
                raise ValueError(f"{path}: {arm} missing bilateral DN means at row {i}")
            if not isinstance(row.get("dn_type_spikes"), dict):
                raise ValueError(f"{path}: {arm} missing bilateral DN spike counts at row {i}")
            if "cmd_yaw_rate_rad_s" not in row:
                raise ValueError(f"{path}: {arm} missing decoder command at row {i}")
    doc["_steps"] = {name: arms[name]["steps"] for name in ARMS}
    return doc["_steps"]["original_rgb"]


def _pair(row: dict[str, Any], field: str, pop: str) -> np.ndarray:
    pair = np.asarray(row[field][pop], dtype=float)
    if pair.shape != (2,) or not np.all(np.isfinite(pair)):
        raise ValueError(f"invalid bilateral pair for {field}.{pop}")
    return pair


def _trace(rows: list[dict[str, Any]], arm: str, key: str, pop: str | None = None):
    if pop is None:
        return np.asarray([float(r[arm][key]) for r in rows], dtype=float)
    return np.asarray([_pair(r[arm], key, pop) for r in rows], dtype=float)


def _first_diff(delta: np.ndarray, tolerance: float) -> int | None:
    changed = np.flatnonzero(np.any(np.abs(delta) > tolerance, axis=tuple(range(1, delta.ndim))) if delta.ndim > 1 else np.abs(delta) > tolerance)
    return int(changed[0]) if len(changed) else None


def _metrics(records: dict[str, dict[str, Any]], condition: str, command_tolerance: float):
    result = {}
    for side, doc in records.items():
        arms = doc["_steps"]
        base = arms["original_rgb"]
        pops = sorted(set.intersection(*(set(r["dn_type_mean_spikes_per_cell"]) for r in base)))
        arm_result = {}
        for arm in ARMS[1:]:
            rows = arms[arm]
            population = {}
            for pop in pops:
                ref = np.asarray([_pair(r, "dn_type_spikes", pop) for r in base], dtype=np.int64)
                val = np.asarray([_pair(r, "dn_type_spikes", pop) for r in rows], dtype=np.int64)
                delta = val - ref
                peak_flat = int(np.argmax(np.abs(delta)))
                peak_bin, peak_side = divmod(peak_flat, 2)
                first = _first_diff(delta, 0)
                first_left = _first_diff(delta[:, 0], 0)
                first_right = _first_diff(delta[:, 1], 0)
                peak_left_bin = int(np.argmax(np.abs(delta[:, 0])))
                peak_right_bin = int(np.argmax(np.abs(delta[:, 1])))
                population[pop] = {
                    "first_changed_bin_1based": None if first is None else first + 1,
                    "first_changed_time_s": None if first is None else (first + 1) * .01,
                    "first_changed_side": None if first is None else ("left" if delta[first, 0] != 0 else "right"),
                    "first_left_changed_bin_1based": None if first_left is None else first_left + 1,
                    "first_left_changed_time_s": None if first_left is None else (first_left + 1) * .01,
                    "first_right_changed_bin_1based": None if first_right is None else first_right + 1,
                    "first_right_changed_time_s": None if first_right is None else (first_right + 1) * .01,
                    "peak_abs_delta_spikes_per_10ms": int(abs(delta[peak_bin, peak_side])),
                    "peak_delta_signed": float(delta[peak_bin, peak_side]),
                    "peak_bin_1based": peak_bin + 1,
                    "peak_time_s": (peak_bin + 1) * .01,
                    "peak_side": ("left", "right")[peak_side],
                    "peak_left_abs": int(np.max(np.abs(delta[:, 0]))),
                    "peak_right_abs": int(np.max(np.abs(delta[:, 1]))),
                    "peak_left_bin_1based": peak_left_bin + 1,
                    "peak_right_bin_1based": peak_right_bin + 1,
                }
            ref_cmd = np.asarray([float(r["cmd_yaw_rate_rad_s"]) for r in base])
            cmd = np.asarray([float(r["cmd_yaw_rate_rad_s"]) for r in rows])
            dcmd = cmd - ref_cmd
            first_cmd = _first_diff(dcmd, command_tolerance)
            peak_cmd = int(np.argmax(np.abs(dcmd)))
            arm_result[arm] = {
                "dn": population,
                "first_changed_cmd_bin_1based": None if first_cmd is None else first_cmd + 1,
                "first_changed_cmd_time_s": None if first_cmd is None else (first_cmd + 1) * .01,
                "peak_abs_cmd_delta_rad_s": float(abs(dcmd[peak_cmd])),
                "peak_cmd_delta_signed_rad_s": float(dcmd[peak_cmd]),
                "peak_cmd_bin_1based": peak_cmd + 1,
                "peak_cmd_time_s": (peak_cmd + 1) * .01,
                "orn_source_comparison": {
                    "mismatch_steps": sum(not r.get("orn_output_matches_source", True) for r in rows),
                    "different_cells_left_total": sum(int(r.get("orn_different_cells_left", 0)) for r in rows),
                    "different_cells_right_total": sum(int(r.get("orn_different_cells_right", 0)) for r in rows),
                },
            }
        moving = arms["moving_background"]
        static = arms["static_background"]
        direct_dn = {}
        for pop in pops:
            delta = (np.asarray([_pair(r, "dn_type_spikes", pop) for r in moving], dtype=np.int64) -
                     np.asarray([_pair(r, "dn_type_spikes", pop) for r in static], dtype=np.int64))
            first_l, first_r = _first_diff(delta[:, 0], 0), _first_diff(delta[:, 1], 0)
            peak_flat = int(np.argmax(np.abs(delta)))
            peak_bin, peak_side = divmod(peak_flat, 2)
            peak_l, peak_r = int(np.argmax(np.abs(delta[:, 0]))), int(np.argmax(np.abs(delta[:, 1])))
            direct_dn[pop] = {"first_left_changed_bin_1based": None if first_l is None else first_l + 1,
                              "first_right_changed_bin_1based": None if first_r is None else first_r + 1,
                              "peak_left_abs_spikes": int(np.max(np.abs(delta[:, 0]))),
                              "peak_left_bin_1based": peak_l + 1,
                              "peak_right_abs_spikes": int(np.max(np.abs(delta[:, 1]))),
                              "peak_right_bin_1based": peak_r + 1,
                              "largest_abs_spikes": int(abs(delta[peak_bin, peak_side])),
                              "largest_side": ("left", "right")[peak_side],
                              "largest_bin_1based": peak_bin + 1}
        direct_cmd = np.asarray([float(a["cmd_yaw_rate_rad_s"]) - float(b["cmd_yaw_rate_rad_s"])
                                 for a, b in zip(moving, static)])
        direct_first = _first_diff(direct_cmd, command_tolerance)
        direct_peak = int(np.argmax(np.abs(direct_cmd)))
        moving_vs_static = {"dn_spikes": direct_dn,
                            "first_changed_cmd_bin_1based": None if direct_first is None else direct_first + 1,
                            "peak_abs_cmd_delta_rad_s": float(abs(direct_cmd[direct_peak])),
                            "peak_cmd_bin_1based": direct_peak + 1}
        # Exact replay against source flight JSON is supplied by the replay writer;
        # retain its reported fidelity and independently ensure trajectories align.
        reported_fidelity = doc["arms"]["original_rgb"].get("fidelity_vs_original_flight", {})
        source = doc.get("original_fidelity", reported_fidelity)
        source_dn = source.get("max_abs_dn_mean_error_spikes_per_cell_step") if isinstance(source, dict) else None
        source_cmd = source.get("max_abs_command_error_rad_s") if isinstance(source, dict) else None
        # Independently verify the replay's own source-fidelity annotations when present.
        embedded_dn = []
        embedded_cmd = []
        for row in base:
            original_dn = row.get("original_dn_type_means")
            if isinstance(original_dn, dict):
                for pop in pops:
                    if pop in original_dn:
                        embedded_dn.extend(np.abs(_pair(row, "dn_type_mean_spikes_per_cell", pop) - np.asarray(original_dn[pop], dtype=float)).tolist())
            if "original_cmd_yaw_rate_rad_s" in row:
                embedded_cmd.append(abs(float(row["cmd_yaw_rate_rad_s"]) - float(row["original_cmd_yaw_rate_rad_s"])))
        verified_dn = max(embedded_dn, default=None)
        verified_cmd = max(embedded_cmd, default=None)
        result[side] = {"condition": condition, "frame_count": len(base), "arm_metrics": arm_result,
                        "replay_fidelity": source,
                        "independently_verified_embedded_source_max_abs_dn_delta": verified_dn,
                        "independently_verified_embedded_source_max_abs_command_delta": verified_cmd,
                        "reported_source_max_abs_dn_delta": source_dn,
                        "reported_source_max_abs_command_delta": source_cmd,
                        "moving_vs_static": moving_vs_static,
                        "interpretation": "moving-vs-static is the frozen-pose contrast for background motion after both bananas are hidden; original-vs-masked changes both banana visibility and resulting image pixels."}
    return result


def _display_pops(doc: dict[str, Any]):
    arms = doc["_steps"]
    original = arms["original_rgb"]
    candidates = ("moving_background", "static_background")
    pops = sorted(set.intersection(*(set(r["dn_type_mean_spikes_per_cell"]) for r in original)))
    def prominence(pop):
        return max(float(np.max(np.abs(np.asarray([_pair(r, "dn_type_mean_spikes_per_cell", pop) for r in arms[a]]) -
                                       np.asarray([_pair(r, "dn_type_mean_spikes_per_cell", pop) for r in original])))) for a in candidates)
    return sorted(pops, key=prominence, reverse=True)[:4]


def _eye_arrays(path: Path, side: str):
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as z:
        required = {f"{arm}_{eye}" for arm in ("original_rgb", "moving_background_rgb", "static_background_rgb")
                    for eye in ("left", "right")}
        required |= {"capture_pose_xyz_m", "capture_pose_yaw_rad", "t_s"}
        missing = required - set(z.files)
        if missing:
            raise ValueError(f"{path}: missing image arrays {sorted(missing)}")
        arrays = {k: z[k].copy() for k in required}
    image_keys = tuple(f"{arm}_{eye}" for arm in ("original_rgb", "moving_background_rgb", "static_background_rgb") for eye in ("left", "right"))
    shapes = {arrays[k].shape for k in image_keys}
    if len(shapes) != 1 or len(next(iter(shapes))) != 4 or next(iter(shapes))[1:] != (120, 160, 3):
        raise ValueError(f"{path}: expected aligned N x 120 x 160 x 3 RGB images")
    image_count = next(iter(shapes))[0]
    if image_count != 501 or arrays["capture_pose_xyz_m"].shape != (501, 3) or arrays["capture_pose_yaw_rad"].shape != (501,) or arrays["t_s"].shape != (501,):
        raise ValueError(f"{path}: expected 501 aligned eye frames and capture-pose metadata")
    if not np.allclose(arrays["t_s"], np.arange(501) * .01, rtol=0, atol=1e-9):
        raise ValueError(f"{path}: capture timestamps are not 0..5 s at 10 ms intervals")
    return arrays


def _source_fidelity(replay_rows: list[dict[str, Any]], source_doc: dict[str, Any], command_tolerance: float):
    source_frames = source_doc.get("frames", [])
    if len(source_frames) != len(replay_rows) + 1:
        raise ValueError(f"source flight frame count {len(source_frames)} does not align with {len(replay_rows)} replay bins")
    dn_delta, cmd_delta = [], []
    for step, row in enumerate(replay_rows, start=1):
        source = source_frames[step]
        source_dn = source.get("dn_type_means", {})
        replay_dn = row.get("dn_type_mean_spikes_per_cell", {})
        for pop in sorted(set(source_dn) & set(replay_dn)):
            dn_delta.extend(np.abs(np.asarray(replay_dn[pop], dtype=float) - np.asarray(source_dn[pop], dtype=float)).tolist())
        cmd_delta.append(abs(float(row["cmd_yaw_rate_rad_s"]) - float(source.get("cmd_yaw_rate_rad_s", math.nan))))
    if not dn_delta or not np.all(np.isfinite(dn_delta + cmd_delta)):
        raise ValueError("could not compute finite replay fidelity against archived source JSON")
    return {"matched_source_bins": len(replay_rows), "max_abs_dn_mean_delta": max(dn_delta),
            "mean_abs_dn_mean_delta": float(np.mean(dn_delta)), "max_abs_command_delta_rad_s": max(cmd_delta),
            "mean_abs_command_delta_rad_s": float(np.mean(cmd_delta)),
            "dn_means_within_1e-12": max(dn_delta) <= 1e-12,
            "command_within_tolerance": max(cmd_delta) <= command_tolerance,
            "command_tolerance_rad_s": command_tolerance}


def _validate_mask_cache(path: Path, source_eye_path: Path):
    with np.load(path, allow_pickle=False) as cache, np.load(source_eye_path, allow_pickle=False) as source:
        metadata = json.loads(str(cache["metadata_json"].item()))
        if metadata.get("moving_background_arm_semantics") != "both banana targets hidden; none-visible scenery rendered at each exact recorded capture pose":
            raise ValueError(f"{path}: unexpected moving-background semantics")
        if metadata.get("none_visible_only_background") is not True or metadata.get("max_pose_position_error_m") != 0.0 or metadata.get("max_pose_yaw_error_rad") != 0.0:
            raise ValueError(f"{path}: moving-background camera poses or no-target render metadata failed")
        max_error = int(metadata.get("both_visible_max_abs_rgb_error", 999))
        tolerance = int(metadata.get("reference_pixel_tolerance_rgb_levels", -1))
        if tolerance != 1 or max_error > tolerance:
            raise ValueError(f"{path}: same-pose both-visible calibration exceeds its declared 1-LSB bound")
        output = {"both_visible_max_abs_rgb_error": max_error,
                  "both_visible_different_pixels_total_both_eyes_all_frames": int(metadata.get("both_visible_different_pixels_total_both_eyes_all_frames", -1)),
                  "reference_pixel_tolerance_rgb_levels": tolerance,
                  "max_pose_position_error_m": float(metadata["max_pose_position_error_m"]),
                  "max_pose_yaw_error_rad": float(metadata["max_pose_yaw_error_rad"]),
                  "mask_pixel_count_by_eye": {}}
        for eye in ("left", "right"):
            original = cache[f"original_rgb_{eye}"]
            moving = cache[f"moving_background_rgb_{eye}"]
            none = cache[f"none_visible_rgb_{eye}"]
            mask = cache[f"banana_mask_{eye}"]
            static = cache[f"static_background_rgb_{eye}"]
            if not np.array_equal(original, source[eye]):
                raise ValueError(f"{path}: cached archived {eye} pixels differ from the source NPZ")
            if mask.shape != original.shape[:-1] or none.shape != original.shape or moving.shape != original.shape:
                raise ValueError(f"{path}: malformed {eye} image mask arrays")
            if not np.array_equal(moving[~mask], original[~mask]) or not np.array_equal(moving[mask], none[mask]):
                raise ValueError(f"{path}: {eye} moving-background composite differs outside/inside its mask")
            if not np.array_equal(static, np.repeat(moving[:1], len(moving), axis=0)):
                raise ValueError(f"{path}: {eye} static background is not the first no-target frame repeated")
            output["mask_pixel_count_by_eye"][eye] = {"total_masked_pixels": int(np.count_nonzero(mask)),
                                                        "max_per_frame": int(np.max(np.count_nonzero(mask, axis=(1, 2))))}
        return output


def _bbox(a: np.ndarray, b: np.ndarray, threshold: int = 10):
    delta = np.max(np.abs(a.astype(np.int16) - b.astype(np.int16)), axis=2)
    ys, xs = np.where(delta > threshold)
    if not len(xs):
        return (0, 0, a.shape[1], a.shape[0])
    # Add margin around the changed pixels; crops remain comparable at each pose.
    pad = 10
    return (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(a.shape[1], int(xs.max()) + pad + 1), min(a.shape[0], int(ys.max()) + pad + 1))


def _draw_image_panel(draw, box, img, title, x, y, width, height, zoom_box=None):
    draw.text((x, y), title, fill=INK, font=_font(17, True))
    thumb = Image.fromarray(img).resize((width, height), Image.Resampling.NEAREST)
    box.paste(thumb, (x, y + 26))
    if zoom_box:
        crop = Image.fromarray(img).crop(zoom_box)
        crop.thumbnail((width, height), Image.Resampling.NEAREST)
        zw, zh = crop.size
        zx, zy = x + width - zw, y + 26 + height - zh
        box.paste(crop, (zx, zy))
        draw.rectangle((zx, zy, zx + zw - 1, zy + zh - 1), outline=ORANGE, width=2)


def _chart(draw, box, bounds, traces, title, ylabel, colors, start: int, stop: int, clamp_zero=True):
    x0, y0, x1, y1 = bounds
    draw.text((x0, y0 - 24), title, fill=INK, font=_font(18, True))
    draw.rectangle(bounds, outline=GRID, width=1)
    lo = min(float(np.min(v[start:stop])) for v, _ in traces)
    hi = max(float(np.max(v[start:stop])) for v, _ in traces)
    if clamp_zero:
        lo = min(0.0, lo)
    if hi <= lo:
        hi = lo + 1.0
    pad = (hi - lo) * .08
    lo, hi = lo - pad, hi + pad
    for i in range(1, 5):
        yy = y1 - i * (y1 - y0) / 5
        draw.line((x0, yy, x1, yy), fill=(234, 237, 240), width=1)
    for values, color in traces:
        denom = max(1, stop - start - 1)
        pts = [(x0 + j / denom * (x1 - x0), y1 - (float(values[k]) - lo) / (hi - lo) * (y1 - y0))
               for j, k in enumerate(range(start, stop))]
        if len(pts) > 1:
            draw.line(pts, fill=color, width=2)
    draw.text((x0 + 4, y0 + 3), f"{hi:.3g}", fill=MUTED, font=_font(12))
    draw.text((x0 + 4, y1 - 16), f"{lo:.3g} {ylabel}", fill=MUTED, font=_font(12))
    draw.text((x0, y1 + 2), f"{start * .01:.2f}s", fill=MUTED, font=_font(10))
    end_label = f"{stop * .01:.2f}s"
    draw.text((x1 - 34, y1 + 2), end_label, fill=MUTED, font=_font(10))


def _frame(side: str, index: int, arrays: dict[str, np.ndarray], doc: dict[str, Any], report_metrics):
    arms = doc["_steps"]
    original = arms["original_rgb"]
    candidate_arms = ("moving_background", "static_background")
    pops = _display_pops(doc)
    frame = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(frame)
    d.text((38, 22), f"Banana masking replay · {side.upper()} trajectory", fill=INK, font=_font(28, True))
    d.text((40, 63), "Archived camera pixels + replayed neural and decoder output · frozen body-pose sequence", fill=MUTED, font=_font(17))
    idx = min(index, len(arms["original_rgb"]) - 1)
    image_idx = min(idx + 1, len(arrays[f"original_rgb_{side}"]) - 1)
    t = float(arms["original_rgb"][idx]["t_s"])
    # Paired camera images are true archived/reconstructed pixels at one pose.
    current_zoom = _bbox(arrays["original_rgb_left"][image_idx], arrays["moving_background_rgb_left"][image_idx])
    _draw_image_panel(d, frame, arrays["original_rgb_left"][image_idx], "ORIGINAL · anatomical left eye", 40, 105, 250, 188, current_zoom)
    _draw_image_panel(d, frame, arrays["moving_background_rgb_left"][image_idx], "MASKED · anatomical left eye", 315, 105, 250, 188, current_zoom)
    _draw_image_panel(d, frame, arrays["original_rgb_right"][image_idx], "ORIGINAL · anatomical right eye", 590, 105, 250, 188, None)
    _draw_image_panel(d, frame, arrays["moving_background_rgb_right"][image_idx], "MASKED · anatomical right eye", 865, 105, 250, 188, None)
    d.rounded_rectangle((1150, 118, 1550, 350), radius=10, fill=(255, 255, 255), outline=GRID, width=2)
    d.text((1170, 136), "POSE LOCK", fill=PURPLE, font=_font(17, True))
    d.text((1170, 169), f"bin {idx+1:03d} / {len(arms['original_rgb'])}", fill=INK, font=_font(17))
    d.text((1170, 197), f"t = {t:.2f} s  ·  10 ms bins", fill=INK, font=_font(16))
    d.text((1170, 228), "No physics or policy step", fill=MUTED, font=_font(15))
    d.text((1170, 259), "Static background · left eye", fill=INK, font=_font(14, True))
    static_thumb = Image.fromarray(arrays["static_background_rgb_left"][0]).resize((150, 75), Image.Resampling.NEAREST)
    frame.paste(static_thumb, (1170, 282))
    d.rectangle((1169, 281, 1321, 358), outline=GRID, width=1)

    # Each neural population uses actual bilateral means from the replay log.
    start, stop = 0, min(len(original), idx + 1)
    for p_i, pop in enumerate(pops):
        row_y = 390 + p_i * 120
        d.text((42, row_y - 18), f"DN {pop} · mean spikes / cell / 10 ms · L dark, R light", fill=INK, font=_font(16, True))
        if p_i == 0:
            for legend_i, (label, color) in enumerate((("original", BLUE), ("masked", ORANGE), ("static", PURPLE))):
                x = 900 + legend_i * 170
                d.line((x, 364, x + 22, 364), fill=color, width=4)
                d.text((x + 29, 356), label, fill=INK, font=_font(13))
        bounds = (355, row_y, 1535, row_y + 88)
        series = []
        for arm, color in zip(("original_rgb", *candidate_arms), (BLUE, ORANGE, PURPLE)):
            for eye, tint in ((0, color), (1, tuple(int(c * .62 + 255 * .38) for c in color))):
                series.append((np.asarray([_pair(r, "dn_type_mean_spikes_per_cell", pop)[eye] for r in arms[arm]]), tint))
        _chart(d, frame, bounds, series, "", "", [BLUE, ORANGE, GREEN, PURPLE], start, stop)

    # Decoder command panel shows each actual replay arm.
    y = 390 + len(pops) * 120 + 40
    d.text((42, y - 24), "Decoder command · yaw rate (rad/s)", fill=INK, font=_font(17, True))
    cmd_series = [(np.asarray([r["cmd_yaw_rate_rad_s"] for r in arms[a]], dtype=float), c)
                  for a, c in zip(("original_rgb", *candidate_arms), (BLUE, ORANGE, PURPLE))]
    _chart(d, frame, (355, y, 1535, y + 80), cmd_series, "", "", [BLUE, ORANGE, GREEN, PURPLE], start, stop, clamp_zero=False)
    d.text((42, H - 28), f"t={t:.2f}s · curves show all prior 10 ms bins; complete first/peak timings are in the report", fill=MUTED, font=_font(14))
    return frame


def _encoder_probe(ffmpeg: str) -> tuple[str, bool]:
    args = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
            f"color=c=white:s={W}x{H}:r={FPS}", "-frames:v", "1", "-c:v", "h264_nvenc", "-gpu", "0",
            "-preset", "p4", "-rc", "vbr", "-cq", "22", "-pix_fmt", "yuv420p", "-f", "null", "-"]
    p = subprocess.run(args, capture_output=True, text=True, timeout=30, check=False)
    return (p.stderr.strip() or p.stdout.strip(), p.returncode == 0)


def _write_video(path: Path, frames, frame_count: int, log_path: Path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to encode the evidence MP4")
    probe, ok = _encoder_probe(ffmpeg)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"ffmpeg={ffmpeg}\n")
        log.write(f"encoder probe: h264_nvenc {'-gpu 0 passed on this machine' if ok else 'unavailable'}\n")
        if probe:
            log.write(f"encoder probe output: {probe[-2000:]}\n")
        if not ok:
            raise RuntimeError(f"NVIDIA h264_nvenc encoder probe failed; see diagnostic in {log_path}. No CPU fallback was used.")
        codec = "h264_nvenc"
        args = [ffmpeg, "-y", "-hide_banner", "-loglevel", "warning", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", codec]
        args += ["-gpu", "0", "-preset", "p5", "-rc", "vbr", "-cq", "22", "-pix_fmt", "yuv420p", str(path)]
        log.write(f"command={subprocess.list2cmdline(args)}\n")
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            assert proc.stdin is not None
            for f in frames:
                proc.stdin.write(np.asarray(f, dtype=np.uint8).tobytes())
            proc.stdin.close()
            stderr = proc.stderr.read() if proc.stderr is not None else b""
            rc = proc.wait(timeout=240)
        except Exception:
            proc.kill()
            proc.wait()
            raise
        log.write(f"command codec={codec} fps={FPS} dimensions={W}x{H} frames={frame_count}\n")
        log.write(stderr.decode("utf-8", errors="replace"))
        if rc:
            raise RuntimeError(f"ffmpeg failed ({rc}); see {log_path}")


def _verify_video(path: Path, count: int):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe is required to verify the generated MP4")
    p = subprocess.run([ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,nb_read_frames", "-of", "json", str(path)], capture_output=True, text=True, timeout=120, check=False)
    if p.returncode:
        raise RuntimeError(f"ffprobe failed: {p.stderr}")
    stream = json.loads(p.stdout)["streams"][0]
    if stream.get("codec_name") != "h264" or int(stream.get("nb_read_frames", -1)) != count or (int(stream.get("width", 0)), int(stream.get("height", 0))) != (W, H):
        raise RuntimeError(f"MP4 verification mismatch: {stream}")
    return stream


def _write_report(metrics: dict[str, Any], source_files: list[Path], artifacts: list[Path], output: Path):
    lines = ["# Frozen-pose banana masking replay", "",
             "This is a deterministic re-analysis of recorded binocular images and replay logs. Each condition replays the same recorded body poses; no flight or long brain simulation is run here.", "",
             "## How to read the comparisons", "",
             "- `original_rgb` is the exact archived eye sequence. Fidelity is independently recomputed against the original flight JSON at the corresponding 10 ms steps.",
             "- `moving_background` hides both bananas in the archived images at each recorded pose while preserving scene motion.",
             "- `static_background` repeats the no-target image from the first pose. It removes both banana visibility and background optic flow; this comparison cannot isolate target masking from loss of scene motion.",
             "- DN differences use exact integer spike counts for each frozen selected population in each 10 ms step. Curves show mean spikes per cell per 10 ms. Decoder first-change uses the declared absolute threshold of 1e-8 rad/s by default; peaks are maximum absolute differences from original replay.", "",
             "## Results", ""]
    for side, data in metrics.items():
        lines += [f"### {side.title()} trajectory", "", f"Replay bins: {data['frame_count']}; duration: {data['frame_count']*.01:.2f} s.", "",
                  f"Original replay fidelity independently recomputed against the source flight JSON: `{json.dumps(data['source_fidelity_verified'], sort_keys=True)}`.", "",
                  f"Image-mask validation: `{json.dumps(data['image_mask_validation'], sort_keys=True)}`. Archived pixels are retained exactly outside the per-pose banana mask; masked pixels use the same-pose no-target render.", "",
                  "| Input arm | First decoder change | Peak decoder change (bin) | DN population | First L / R DN change | Peak L / R spike-count change (bin) | Largest DN peak (side, bin) |", "|---|---:|---:|---|---:|---:|---:|"]
        for arm, m in data["arm_metrics"].items():
            first = "none" if m["first_changed_cmd_time_s"] is None else f"{m['first_changed_cmd_time_s']:.2f}s (bin {m['first_changed_cmd_bin_1based']})"
            peakcmd = f"{m['peak_abs_cmd_delta_rad_s']:.4g} ({m['peak_cmd_bin_1based']})"
            for pop, dm in m["dn"].items():
                fleft = "none" if dm["first_left_changed_time_s"] is None else f"{dm['first_left_changed_time_s']:.2f}s"
                fright = "none" if dm["first_right_changed_time_s"] is None else f"{dm['first_right_changed_time_s']:.2f}s"
                fpop = f"L {fleft} / R {fright}"
                ppop = f"{dm['peak_abs_delta_spikes_per_10ms']} ({dm['peak_side']}, {dm['peak_bin_1based']})"
                plr = f"{dm['peak_left_abs']:.4g} (bin {dm['peak_left_bin_1based']}) / {dm['peak_right_abs']:.4g} (bin {dm['peak_right_bin_1based']})"
                lines.append(f"| {ARM_LABELS[arm]} | {first} | {peakcmd} | {pop} | {fpop} | {plr} | {ppop} |")
        orn = "; ".join(f"{ARM_LABELS[arm]}: {m['orn_source_comparison']['mismatch_steps']} steps, "
                         f"{m['orn_source_comparison']['different_cells_left_total']} left + "
                         f"{m['orn_source_comparison']['different_cells_right_total']} right ORN cell-bin outputs differed"
                         for arm, m in data["arm_metrics"].items())
        lines += ["", f"Archived ORN-output comparison by arm: {orn}.",
                  "External odor rates and frozen camera poses are replayed, but a visual intervention can change recurrent network state and subsequent ORN cell-bin outputs; those mismatches are recorded as a limitation of interpreting the masked arms as a pure image-only intervention."]
        direct = data["moving_vs_static"]
        first = "none" if direct["first_changed_cmd_bin_1based"] is None else f"bin {direct['first_changed_cmd_bin_1based']} ({direct['first_changed_cmd_bin_1based']*.01:.2f}s)"
        lines += ["", "Moving background vs static background, with both bananas hidden", "",
                  f"First decoder change > 1e-8 rad/s: {first}; peak absolute command difference: {direct['peak_abs_cmd_delta_rad_s']:.4g} rad/s at bin {direct['peak_cmd_bin_1based']} ({direct['peak_cmd_bin_1based']*.01:.2f}s).", "",
                  "| DN population | First L / R count change | Peak L / R count change (bin) | Largest absolute change (side, bin) |", "|---|---:|---:|---:|"]
        for pop, dm in direct["dn_spikes"].items():
            fl = "none" if dm["first_left_changed_bin_1based"] is None else f"bin {dm['first_left_changed_bin_1based']}"
            fr = "none" if dm["first_right_changed_bin_1based"] is None else f"bin {dm['first_right_changed_bin_1based']}"
            plr = f"{dm['peak_left_abs_spikes']} (bin {dm['peak_left_bin_1based']}) / {dm['peak_right_abs_spikes']} (bin {dm['peak_right_bin_1based']})"
            largest = f"{dm['largest_abs_spikes']} ({dm['largest_side']}, {dm['largest_bin_1based']})"
            lines.append(f"| {pop} | L {fl} / R {fr} | {plr} | {largest} |")
        lines += ["", "Interpretation: the moving-background arm removes both bananas while preserving the sequence of other moving visual structure and frozen body poses. At the image level, moving-vs-static changes background motion while both arms hide both bananas and hold the poses fixed. The recorded downstream ORN mismatches show that neural responses can diverge beyond this pixel-level intervention, so the measured difference includes the network’s response to that changed input. It still does not predict a freely moving fly, whose later poses could change. There is one frozen trajectory per condition; these traces provide no between-trial uncertainty interval. Masked pixels, finite time bins, the 1e-8 rad/s decoder threshold, and the recorded pose path bound the interpretation.", ""]
    lines += ["## Source inputs", "", "| File | SHA-256 |", "|---|---|"]
    import hashlib
    for path in source_files:
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"| `{path.relative_to(ROOT).as_posix()}` | `{h}` |")
    lines += ["", "## Generated outputs", "", "| File | SHA-256 |", "|---|---|"]
    for path in artifacts:
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"| [`{path.name}`]({path.name}) | `{h}` |")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA)
    parser.add_argument("--command-tolerance", type=float, default=COMMAND_CHANGE_TOLERANCE,
                        help="absolute rad/s threshold for first decoder-command change; DN spike counts compare exactly")
    parser.add_argument("--max-video-frames", type=int, default=125,
                        help="25 fps frames sampled across the recorded replay")
    args = parser.parse_args()
    out = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    replay_paths = {s: out / f"s227-{s}-replay.json" for s in ("left", "right")}
    records = {s: _load_json(p) for s, p in replay_paths.items()}
    for side, doc in records.items():
        _validate_record(doc, replay_paths[side])
    global H
    H = 390 + max(len(_display_pops(doc)) for doc in records.values()) * 120 + 40 + 130
    metrics = _metrics(records, "s227 frozen pose", args.command_tolerance)
    source_paths = {s: ROOT / "reports" / "fly-vision" / "flight" / f"s227-{s}-vision.json" for s in records}
    source_docs = {s: _load_json(p) for s, p in source_paths.items()}
    source_eye_paths = {s: ROOT / "reports" / "fly-vision" / "flight" / f"s227-{s}-vision-eyes.npz" for s in records}
    prepared_paths = {s: out / f"s227-{s}-prepared-v2.npz" for s in records}
    input_paths = list(replay_paths.values()) + list(prepared_paths.values()) + list(source_paths.values()) + list(source_eye_paths.values())
    arrays = {s: _eye_arrays(prepared_paths[s], s) for s in records}
    for side, doc in records.items():
        source = source_docs[side]["frames"]
        if len(source) != len(arrays[side]["t_s"]):
            raise ValueError(f"{side}: archived source frames and eye images do not align")
        capture_source = [source[max(0, i - 1)] for i in range(len(source))]
        if not np.allclose(arrays[side]["capture_pose_xyz_m"], np.asarray([f["xyz_m"] for f in capture_source]), rtol=0, atol=1e-9):
            raise ValueError(f"{side}: archived eye frames are not aligned to original body positions")
        if not np.allclose(arrays[side]["capture_pose_yaw_rad"], np.asarray([f["yaw_rad"] for f in capture_source]), rtol=0, atol=1e-9):
            raise ValueError(f"{side}: archived eye frames are not aligned to original body headings")
        with np.load(source_eye_paths[side]) as archive:
            for eye in ("left", "right"):
                if not np.array_equal(arrays[side][f"original_rgb_{eye}"], archive[eye]):
                    raise ValueError(f"{side}: prepared {eye} eye pixels differ from the archived source")
                static = arrays[side][f"static_background_rgb_{eye}"]
                if not np.all(static == static[0]):
                    raise ValueError(f"{side}: static-background replay image changed over time for {eye}")
        fidelity = _source_fidelity(doc["_steps"]["original_rgb"], source_docs[side], args.command_tolerance)
        metrics[side]["source_fidelity_verified"] = fidelity
        metrics[side]["image_mask_validation"] = _validate_mask_cache(prepared_paths[side], source_eye_paths[side])
    report = out / "banana-masking-replay.md"
    metrics_path = out / "banana-masking-replay-metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Still figure at the time of the largest command divergence.
    figures = []
    for side, doc in records.items():
        arms = doc["_steps"]
        command_deltas = [np.asarray([float(a["cmd_yaw_rate_rad_s"]) - float(b["cmd_yaw_rate_rad_s"])
                                      for a, b in zip(arms[arm], arms["original_rgb"])])
                          for arm in ("moving_background", "static_background")]
        max_command = max(float(np.max(np.abs(delta))) for delta in command_deltas)
        if max_command > 0:
            idx = int(np.argmax(np.maximum.reduce([np.abs(delta) for delta in command_deltas])))
        else:
            dn_deltas = []
            for arm in ("moving_background", "static_background"):
                for pop in set.intersection(*(set(r["dn_type_spikes"]) for r in arms["original_rgb"])):
                    a = np.asarray([_pair(r, "dn_type_spikes", pop) for r in arms[arm]], dtype=np.int64)
                    b = np.asarray([_pair(r, "dn_type_spikes", pop) for r in arms["original_rgb"]], dtype=np.int64)
                    dn_deltas.append(np.max(np.abs(a - b), axis=1))
            score = np.maximum.reduce(dn_deltas) if dn_deltas else np.zeros(len(arms["original_rgb"]))
            idx = int(np.argmax(score))
        fig = _frame(side, idx, arrays[side], doc, metrics)
        path = out / f"s227-{side}-banana-masking-comparison.png"
        fig.save(path)
        figures.append(path)
        # Video samples full duration in exact chronological order; all 100 Hz
        # data remain in the report JSON even when display frames are decimated.
    videos = []
    logs = []
    frame_count = max(2, args.max_video_frames)
    for side, doc in records.items():
        total = len(doc["_steps"]["original_rgb"])
        indices = np.unique(np.linspace(0, total - 1, frame_count, dtype=int))
        frames = (_frame(side, int(i), arrays[side], doc, metrics) for i in indices)
        video = out / f"s227-{side}-banana-masking.mp4"
        log = out / f"s227-{side}-banana-masking.render.log"
        _write_video(video, frames, len(indices), log)
        probe = _verify_video(video, len(indices))
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"ffprobe={shutil.which('ffprobe')}\n")
            stream.write(f"ffprobe verified: {probe}\n")
            stream.write(f"rendered {video.name} ({len(indices)} frames, {FPS} fps, encoder=h264_nvenc)\n")
        videos.append(video)
        logs.append(log)
    artifacts = [metrics_path, *figures, *videos, *logs]
    _write_report(metrics, input_paths, artifacts, report)
    print(json.dumps({"report": str(report), "metrics": str(out / "banana-masking-replay-metrics.json"),
                      "figures": [str(p) for p in figures], "videos": [str(p) for p in videos]}, indent=2))


if __name__ == "__main__":
    main()
