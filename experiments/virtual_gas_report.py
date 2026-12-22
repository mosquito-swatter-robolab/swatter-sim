"""Score and render virtual-gas paired pilot records (never launches simulation).

After the runner has produced all four trials:
    python experiments/virtual_gas_report.py all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "virtual-gas"
SIDES = ("left", "right")
CONDITIONS = ("actual", "equalized")
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
DT, DURATION, ENTRY = .01, 2.0, .02
TAU, GAIN, LIMIT = .10, 3.5, 1.5
RATE_MIN, RATE_MAX, SAT, CONTRAST_GAIN = 20., 180., .55, 220.
PLUME_SCALE, ANTENNA_SEP = .08, .0006
SPEED = .14


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_rates(pair: np.ndarray) -> np.ndarray:
    """Reproduce legacy rates from the two post-control dimensionless sensor values."""
    l, r = map(float, pair)
    mean = .5 * (l + r)
    base = RATE_MIN + (RATE_MAX - RATE_MIN) * np.clip(mean / SAT, 0., 1.)
    contrast = (l - r) / (l + r + 1e-12)
    drive = np.clip(contrast * CONTRAST_GAIN, -1., 1.)
    return np.clip([base * (1 + drive), base * (1 - drive)], RATE_MIN, RATE_MAX)


def load(path: Path, side: str, condition: str) -> dict[str, Any]:
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("seed") != 107 or d.get("side") != side or d.get("condition") != condition:
        raise ValueError(f"{path.name}: seed/side/condition mismatch")
    if d.get("status") not in ("duration_reached", "target_entered", "flight_terminated", "completed", "complete"):
        raise ValueError(f"{path.name}: run status {d.get('status')!r}")
    frames = d.get("frames")
    if not isinstance(frames, list) or len(frames) != 201:
        raise ValueError(f"{path.name}: expected full 2 s / 201 frames")
    return d


def score_trial(side: str, condition: str) -> dict[str, Any]:
    path = OUT / f"s107-{side}-{condition}.json"
    d = load(path, side, condition)
    meta, frames = d.get("metadata", {}), d["frames"]
    times = np.asarray([f.get("t_s", math.nan) for f in frames], float)
    if not np.isfinite(times).all() or not np.allclose(np.diff(times), DT, atol=1e-9):
        raise ValueError(f"{path.name}: timestamps are not contiguous 10 ms samples")
    if abs(times[0]) > 1e-9 or times[-1] > DURATION + 1e-9:
        raise ValueError(f"{path.name}: expected start at 0 and no more than 2 s")
    if d.get("status") == "duration_reached" and abs(times[-1] - DURATION) > 1e-9:
        raise ValueError(f"{path.name}: duration_reached record did not reach 2 s")
    sensor_raw = np.asarray([f["sensor_raw_normalized_lr"] for f in frames], float)
    sensor_used = np.asarray([f["sensor_used_normalized_lr"] for f in frames], float)
    rates = np.asarray([f["rates_applied_hz_lr"] for f in frames], float)
    xyz = np.asarray([f["xyz_m"] for f in frames], float)
    yaw = np.asarray([f["yaw_rad"] for f in frames], float)
    commands = np.asarray([f["cmd_yaw_rate_rad_s"] for f in frames], float)
    if sensor_raw.shape != (len(frames), 2) or sensor_used.shape != sensor_raw.shape or rates.shape != sensor_raw.shape:
        raise ValueError(f"{path.name}: bilateral sensor/rate arrays must each have shape (frames, 2)")
    if xyz.shape != (len(frames), 3) or not all(np.isfinite(a).all() for a in (sensor_raw, sensor_used, rates, xyz, yaw, commands)):
        raise ValueError(f"{path.name}: nonfinite or malformed trace arrays")
    expected_used = sensor_raw if condition == "actual" else np.repeat(sensor_raw.mean(axis=1)[:, None], 2, axis=1)
    if not np.allclose(sensor_used, expected_used, atol=1e-10):
        raise ValueError(f"{path.name}: raw-to-used sensor mapping failed for {condition}")
    source = np.asarray(meta.get("source_xyz_m"), float)
    dt = float(meta.get("dt_s", math.nan))
    if source.shape != (3,) or abs(dt - DT) > 1e-12:
        raise ValueError(f"{path.name}: missing source geometry or unexpected 10 ms step")
    expected_offset = np.array([-.18, -.10 if side == "left" else .10, 0.])
    if not np.allclose(source - np.asarray(meta.get("start_xyz_m"), float), expected_offset, atol=1e-9):
        raise ValueError(f"{path.name}: source/start positions differ from frozen seed-107 geometry")
    if abs(float(meta.get("duration_limit_s", math.nan)) - DURATION) > 1e-12 or abs(float(meta.get("threshold_m", math.nan)) - ENTRY) > 1e-12:
        raise ValueError(f"{path.name}: duration or entry threshold differs from frozen plan")
    # Inputs are sampled before advancing; frame i>0's input matches pose i-1.
    sample_xyz = np.vstack((xyz[0], xyz[:-1]))
    sample_yaw = np.r_[yaw[0], yaw[:-1]]
    lateral = np.column_stack((-np.sin(sample_yaw), np.cos(sample_yaw), np.zeros(len(frames))))
    half = ANTENNA_SEP / 2
    reconstructed_raw = np.column_stack([
        np.exp(-np.linalg.norm(sample_xyz + lateral * half - source, axis=1) / PLUME_SCALE),
        np.exp(-np.linalg.norm(sample_xyz - lateral * half - source, axis=1) / PLUME_SCALE),
    ])
    sample_error = float(np.max(np.abs(reconstructed_raw - sensor_raw)))
    if sample_error > 1e-8:
        raise ValueError(f"{path.name}: raw sensor samples do not match recorded pre-advance pose (max error {sample_error})")
    reconstructed_rates = np.asarray([expected_rates(p) for p in sensor_used])
    rate_error = float(np.max(np.abs(reconstructed_rates - rates)))
    if rate_error > 1e-6:
        raise ValueError(f"{path.name}: applied rates do not follow used sensor pair (max error {rate_error})")

    orn_means = np.zeros((len(frames), 2), float)
    for i, f in enumerate(frames):
        for j, key in enumerate(("orn_spikes_left_per_cell", "orn_spikes_right_per_cell")):
            values = np.asarray(f.get(key), float)
            if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
                raise ValueError(f"{path.name}: invalid measured ORN cells at frame {i}")
            orn_means[i, j] = values.mean()
        recorded = np.asarray([f.get("orn_rate_left_hz"), f.get("orn_rate_right_hz")], float)
        # Per-tick spike counts (10 ms bins) convert to Hz by dividing by dt.
        if not np.isfinite(recorded).all() or not np.allclose(recorded, orn_means[i] / DT, atol=1e-8):
            raise ValueError(f"{path.name}: recorded ORN mean Hz mismatch at frame {i}")
    # AntennaSteering's documented low-pass contrast decoder. ORN means here are
    # measured spike counts per cell per 10 ms bin, not applied input rates.
    alpha = DT / (TAU + DT)
    contrast = 0.
    reconstructed_cmd = np.zeros(len(frames), float)
    for i in range(1, len(frames)):
        l, r = orn_means[i]
        raw = (l - r) / (l + r) if l + r else 0.
        contrast += alpha * (raw - contrast)
        reconstructed_cmd[i] = np.clip(GAIN * contrast, -LIMIT, LIMIT)
    cmd_error = float(np.max(np.abs(reconstructed_cmd - commands)))
    if cmd_error > 1e-6:
        raise ValueError(f"{path.name}: reconstructed steering commands differ (max error {cmd_error})")

    # Rebuild 2 ms gap series from the actual 10 ms positions, with target
    # surface coordinates supplied by runner metadata and checked against plan.
    surfaces_meta = meta.get("banana_surface_xyz_m")
    if not isinstance(surfaces_meta, dict):
        raise ValueError(f"{path.name}: missing banana surface geometry")
    fruits = {s: np.asarray(surfaces_meta.get(s), float) for s in SIDES}
    if any(a.ndim != 2 or a.shape[1] != 3 or len(a) < 4 for a in fruits.values()):
        raise ValueError(f"{path.name}: malformed banana surface coordinates")
    dense = np.concatenate([xyz[i] + (xyz[i + 1] - xyz[i]) * (np.arange(5) / 5.)[:, None]
                            for i in range(len(xyz) - 1)] + [xyz[-1:]], axis=0)
    dense_t = np.arange(len(dense)) * .002
    from banana_choice_gap import signed_surface_gap
    gaps = {s: np.asarray([signed_surface_gap(p, fruits[s]) for p in dense]) for s in SIDES}
    first = {s: (float(dense_t[np.flatnonzero(g <= ENTRY)[0]]) if np.any(g <= ENTRY) else None) for s, g in gaps.items()}
    valid = [(t, s) for s, t in first.items() if t is not None]
    first_side = min(valid)[1] if valid else None
    result = "no_entry" if first_side is None else ("tie" if sum(t == min(x[0] for x in valid) for t, _ in valid) > 1 else
              ("target_first" if first_side == side else "other_fruit_first"))
    start_xyz = np.asarray(meta.get("start_xyz_m"), float)
    pose0 = frames[0].get("fly_qpos")
    if start_xyz.shape != (3,) or not np.allclose(xyz[0], start_xyz, atol=1e-8):
        raise ValueError(f"{path.name}: start position differs from frozen geometry")
    if not isinstance(pose0, list) or len(pose0) < 7 or not np.isfinite(np.asarray(pose0, float)).all():
        raise ValueError(f"{path.name}: missing valid initial qpos")
    qpos_rows = [np.asarray(f.get("fly_qpos", []), float) for f in frames]
    if any(q.ndim != 1 or q.shape != qpos_rows[0].shape or not np.isfinite(q).all() for q in qpos_rows):
        raise ValueError(f"{path.name}: malformed/nonfinite recorded Flybody qpos")
    observed_entry = d.get("result", {}).get("entry_time_s", d.get("result", {}).get("entry_time"))
    if observed_entry != (min(t for t in first.values() if t is not None) if any(t is not None for t in first.values()) else None):
        raise ValueError(f"{path.name}: runner entry timestamp differs from independent 2 ms reconstruction")
    runner_choice = d.get("result", {}).get("choice")
    expected_choice = "tie" if result == "tie" else (first_side if first_side is not None else "no_entry")
    if runner_choice != expected_choice:
        raise ValueError(f"{path.name}: runner choice {runner_choice!r} differs from independent first-entry side {expected_choice!r}")
    observed_gaps = np.asarray([f.get("surface_gap_m_lr") for f in frames], float)
    frame_gaps = np.column_stack([[signed_surface_gap(p, fruits[s]) for p in xyz] for s in SIDES])
    if observed_gaps.shape != frame_gaps.shape or not np.allclose(observed_gaps, frame_gaps, atol=1e-8):
        raise ValueError(f"{path.name}: recorded per-frame fruit gaps differ from geometry reconstruction")
    return {"condition": condition, "condition_label": "Raw bilateral sensor pair" if condition == "actual" else "Mean-equalized sensor pair",
            "side": side, "seed": 107, "source": path.relative_to(ROOT).as_posix(), "source_sha256": sha(path),
            "frames": len(frames), "duration_s": float(times[-1]), "timestamps_10ms_pass": True,
            "sensor_sample_reconstruction_max_error": sample_error,
            "raw_to_used_sensor_mapping_pass": True, "rates_reconstruction_max_error_hz": rate_error,
            "used_sensor_units": "dimensionless normalized plume signal", "applied_rate_units": "Hz",
            "measured_orn_mean_units": "spikes per cell per 10 ms bin; mean across each side's six ORN populations",
            "orn_hz_conversion": "measured mean count / 0.01 s", "command_units": "rad/s",
            "command_reconstruction_max_error_rad_s": cmd_error, "initial_position_matches_geometry": True,
            "first_entry_s_recomputed_2ms": first, "first_entry_side_recomputed_2ms": first_side,
            "minimum_surface_gap_m_recomputed_2ms": {s: float(g.min()) for s, g in gaps.items()},
            "runner_entry_time_s": observed_entry, "runner_choice": runner_choice, "result": result,
            "runner_log": path.with_suffix(".log").relative_to(ROOT).as_posix() if path.with_suffix(".log").is_file() else None,
            "runner_log_sha256": sha(path.with_suffix(".log")) if path.with_suffix(".log").is_file() else None,
            "settings": {k: meta.get(k) for k in ("dt_s", "duration_limit_s", "threshold_m", "source_xyz_m", "start_xyz_m", "sensor_model")},
            "frames_data": frames}


def reference_summary() -> dict[str, Any]:
    """Compare separately to archived seed-107 cider ORN trials if present."""
    candidates = [ROOT / "reports/dn-reversal/trials/heldout107-131/ORN" / f"s107-{s}.json" for s in SIDES]
    refs = []
    for side, path in zip(SIDES, candidates):
        if not path.is_file():
            refs.append({"available": False, "side": side, "source": path.relative_to(ROOT).as_posix()})
            continue
        d = json.loads(path.read_text(encoding="utf-8")); fr = d["frames"]
        xyz = np.asarray([f["xyz"] for f in fr], float)
        dense = np.concatenate([xyz[i] + (xyz[i + 1] - xyz[i]) * (np.arange(5) / 5.)[:, None]
                                for i in range(len(xyz) - 1)] + [xyz[-1:]], axis=0)
        dense_t = np.arange(len(dense)) * .002
        from banana_choice_gap import signed_surface_gap
        import banana_guard
        base = np.round(np.asarray(banana_guard._banana_pts(), float), 6)
        gaps = {s: np.asarray([signed_surface_gap(p, base + np.array([0., -.10 if s == "left" else .10, 0.])) for p in dense]) for s in SIDES}
        first = {s: (float(dense_t[np.flatnonzero(g <= ENTRY)[0]]) if np.any(g <= ENTRY) else None) for s, g in gaps.items()}
        found = [(t, s) for s, t in first.items() if t is not None]
        first_side = min(found)[1] if found else None
        measured_orn_mean_hz = {}
        for s, key in (("left", "orn_spikes_left"), ("right", "orn_spikes_right")):
            arrs = [np.asarray(f.get(key, []), float) for f in fr]
            measured_orn_mean_hz[s] = float(np.mean([a.mean() / DT for a in arrs if a.size]))
        refs.append({"available": True, "side": side, "source": path.relative_to(ROOT).as_posix(), "source_sha256": sha(path),
                     "condition_label": "Archived cider six-ORN reference (separate, not matched to virtual gas)",
                     "frames": len(fr), "first_entry_s_recomputed_2ms": first, "first_entry_side_recomputed_2ms": first_side,
                     "minimum_surface_gap_m_recomputed_2ms": {s: float(g.min()) for s, g in gaps.items()},
                     "measured_orn_mean_hz": measured_orn_mean_hz,
                     "duration_s": d.get("duration_s"), "steering": d.get("mode")})
    return {"comparison": "context only; distinct odor and input-generation method", "trials": refs}


def score() -> dict[str, Any]:
    trials = [score_trial(s, c) for s in SIDES for c in CONDITIONS]
    # Each actual/equalized pair shares the same recorded start, pose, source,
    # banana mesh, timestamps, and virtual source definition.
    for side in SIDES:
        pair = [t for t in trials if t["side"] == side]
        paths = [ROOT / t["source"] for t in pair]
        docs = [load(p, side, t["condition"]) for p, t in zip(paths, pair)]
        m0, m1 = (d["metadata"] for d in docs)
        common = ("dt_s", "duration_limit_s", "source_xyz_m", "start_xyz_m", "banana_surface_xyz_m", "sensor_model")
        if any(m0.get(k) != m1.get(k) for k in common):
            raise ValueError(f"s107-{side}: actual/equalized pair geometry or timing differs")
        if not np.array_equal(np.asarray(docs[0]["frames"][0]["fly_qpos"], float),
                              np.asarray(docs[1]["frames"][0]["fly_qpos"], float)):
            raise ValueError(f"s107-{side}: paired initial qpos differs")
    grouped = {s: {c: next(t for t in trials if t["side"] == s and t["condition"] == c)["result"] for c in CONDITIONS} for s in SIDES}
    summary = {"status": "completed", "experiment": "simulation-only virtual-gas two-sensor adapter pilot",
               "interpretation_limit": "One seed per side and synthetic dimensionless sensor values; no measured ppm, fluid dynamics, native CO2 circuit, learning, or biological-engineering claim.",
               "entry_rule": "first interpolated 2 cm fruit surface entry, reconstructed at 2 ms from 10 ms poses",
               "units": {"sensor": "dimensionless normalized signal", "rates": "Hz", "orn_spikes": "spikes/cell/10 ms bin", "orn_mean_hz": "spikes/s/cell", "command": "rad/s", "position": "m"},
               "legacy_adapter": {"rate_min_hz": RATE_MIN, "rate_max_hz": RATE_MAX, "concentration_saturation": SAT,
                                  "contrast_gain": CONTRAST_GAIN, "plume_scale_m": PLUME_SCALE, "antenna_separation_m": ANTENNA_SEP},
               "paired_results_by_side": grouped, "bidirectional_actual_target_first": all(grouped[s]["actual"] == "target_first" for s in SIDES),
               "bidirectional_equalized_no_entry_or_other": all(grouped[s]["equalized"] in ("no_entry", "other_fruit_first") for s in SIDES),
               "archived_cider_seed107_reference": reference_summary(), "trials": trials}
    for t in trials: t.pop("frames_data")
    return summary


def render() -> list[dict[str, Any]]:
    sys.path.insert(0, str(ROOT / "experiments"))
    import multiseed_dn as renderer
    results = []
    with renderer.Logger(OUT / "render.log", mode="a") as log:
        for side in SIDES:
            for condition in CONDITIONS:
                path = OUT / f"s107-{side}-{condition}.json"
                d = load(path, side, condition)
                # Adapt the established light-background NVIDIA renderer's frame
                # schema; keep every actual body pose and gas/ORN trace in raw data.
                frames = d["frames"]
                display = ("Virtual gas / actual sensors" if condition == "actual" else "Virtual gas / equalized sensors") + f" / source {side}"
                population_sizes = {"left": len(frames[0]["orn_spikes_left_per_cell"]),
                                    "right": len(frames[0]["orn_spikes_right_per_cell"])}
                if any(len(f["orn_spikes_left_per_cell"]) != population_sizes["left"] or
                       len(f["orn_spikes_right_per_cell"]) != population_sizes["right"] for f in frames):
                    raise ValueError(f"{path.name}: ORN population size changes between frames")
                mapped = {"seed": 107, "condition": "ORN", "condition_label": display, "candidate_type": display,
                          "odor_side": side, "side": side, "candidate_cell_count": population_sizes,
                          "geometry": d["metadata"], "fruit_gap": {}, "frames": []}
                for f in frames:
                    mapped["frames"].append({"t": f["t_s"], "xyz": f["xyz_m"], "yaw": f["yaw_rad"], "qpos": f["fly_qpos"],
                                             "cmd": f["cmd_yaw_rate_rad_s"], "counts": [f["orn_rate_left_hz"], f["orn_rate_right_hz"]],
                                             "decoder_input": [float(np.mean(f["orn_spikes_left_per_cell"])), float(np.mean(f["orn_spikes_right_per_cell"]))],
                                             "rates": f["rates_applied_hz_lr"], "dp": [0, 0],
                                             "gap": f.get("surface_gap_m_lr"),
                                             "sensor_raw_normalized_lr": f["sensor_raw_normalized_lr"], "sensor_used_normalized_lr": f["sensor_used_normalized_lr"]})
                # The established renderer expects 201 ordinary pose frames and
                # a gap sidecar; compute entry labels from its own saved samples.
                scored = score_trial(side, condition)
                mapped["fruit_gap"] = {"entry_threshold_m": ENTRY,
                    "first_entry_s": scored["first_entry_s_recomputed_2ms"],
                    "first_entry_side": scored["first_entry_side_recomputed_2ms"],
                    "minimum_surface_gap_m": scored["minimum_surface_gap_m_recomputed_2ms"],
                    "result": scored["result"]}
                original_make_frame = renderer._make_frame
                original_steps = renderer.STEPS
                renderer.STEPS = len(frames) - 1
                def virtual_gas_frame(raw: dict[str, Any], arrays: dict[str, Any], index: int, fly: Any, label: str) -> Any:
                    image = original_make_frame(raw, arrays, index, fly, label)
                    from PIL import ImageDraw
                    import dp1m_movie as movie
                    draw = ImageDraw.Draw(image)
                    # Replace the candidate/DP cumulative-count panel entirely:
                    # show only measured per-side ORN mean rates from the runner.
                    draw.rectangle((22, 668, 1418, 879), fill=movie.BG, outline=movie.GRID, width=2)
                    draw.text((40, 679), "Measured ORN firing rate · mean spikes/s/cell", font=movie.F[15], fill=movie.INK)
                    x0, x1, y0, y1 = 100, 1360, 716, 824
                    draw.rectangle((x0, y0, x1, y1), outline=movie.GRID)
                    values = np.asarray(arrays["counts"][:index + 1, :2], dtype=float)
                    vmax = max(1., float(np.max(values)) * 1.1)
                    for tick in np.linspace(0., vmax, 5):
                        yy = y1 - (tick / vmax) * (y1 - y0)
                        draw.line((x0, yy, x1, yy), fill=movie.GRID)
                        draw.text((x0 - 8, yy), f"{tick:.0f}", font=movie.F[11], fill=movie.MUTED, anchor="rm")
                    end_t = float(arrays["t"][-1]) or DT
                    for tick in np.linspace(0., end_t, 5):
                        xx = x0 + (tick / end_t) * (x1 - x0)
                        draw.line((xx, y0, xx, y1), fill=movie.GRID)
                        draw.text((xx, y1 + 5), f"{tick:.1f} s", font=movie.F[11], fill=movie.MUTED, anchor="ma")
                    for channel, color in ((0, movie.BLUE), (1, movie.ORANGE)):
                        points = []
                        for k, rate in enumerate(values[:, channel]):
                            frac = float(arrays["t"][k]) / end_t
                            points.append((x0 + frac * (x1 - x0), y1 - (float(rate) / vmax) * (y1 - y0)))
                        if len(points) > 1:
                            draw.line(points, fill=color, width=3)
                    draw.line((1080, 690, 1110, 690), fill=movie.BLUE, width=3)
                    draw.text((1118, 683), f"Left · n={raw['candidate_cell_count']['left']} cells", font=movie.F[11], fill=movie.INK)
                    draw.line((1270, 690, 1300, 690), fill=movie.ORANGE, width=3)
                    draw.text((1308, 683), f"Right · n={raw['candidate_cell_count']['right']}", font=movie.F[11], fill=movie.INK)
                    draw.rectangle((72, 850, 1020, 870), fill=movie.BG)
                    draw.text((80, 855), "Sensor dimensionless · applied rates Hz · measured mean spikes/s/cell",
                              font=movie.F[11], fill=movie.BLUE)
                    return image
                renderer._make_frame = virtual_gas_frame
                tmp = OUT / f".render-{side}-{condition}.json"
                tmp.write_text(json.dumps(mapped, allow_nan=False), encoding="utf-8")
                target = OUT / f"s107-{side}-{condition}.mp4"
                try:
                    renderer._render_one(tmp, target, display, log)
                    results.append({"source": path.relative_to(ROOT).as_posix(), "source_sha256": sha(path),
                                    "video": target.relative_to(ROOT).as_posix(), "video_sha256": sha(target),
                                    "status": "rendered", "renderer": "existing multiseed_dn; NVIDIA NVENC preferred",
                                    "condition_label": display, "units": "position m; yaw rad; ORN measured mean spikes/cell/s; command rad/s"})
                except Exception as exc:
                    results.append({"source": path.relative_to(ROOT).as_posix(), "video": target.relative_to(ROOT).as_posix(),
                                    "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
                finally:
                    renderer._make_frame = original_make_frame
                    renderer.STEPS = original_steps
                    tmp.unlink(missing_ok=True)
    log_path = OUT / "render.log"
    (OUT / "render-status.json").write_text(json.dumps({"status": "completed" if len(results) == 4 and all(x["status"] == "rendered" for x in results) else "incomplete",
                                                         "renderer_log": log_path.relative_to(ROOT).as_posix() if log_path.exists() else None,
                                                         "renderer_log_sha256": sha(log_path) if log_path.exists() else None,
                                                         "videos": results}, indent=2) + "\n", encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("score", "render", "all"))
    a = p.parse_args(argv)
    try:
        report = score() if a.command in ("score", "all") else None
        if report is not None:
            OUT.mkdir(parents=True, exist_ok=True)
            tmp = OUT / "summary.json.tmp"; tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"); os.replace(tmp, OUT / "summary.json")
            rows = [{k: v for k, v in t.items() if k not in ("settings",)} for t in report["trials"]]
            import csv
            with (OUT / "summary.csv.tmp").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows)
            os.replace(OUT / "summary.csv.tmp", OUT / "summary.csv")
        videos = render() if a.command in ("render", "all") else None
    except Exception as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr); return 1
    print(json.dumps({"summary": str(OUT / "summary.json") if report is not None else None, "videos": videos}, indent=2))
    return int(videos is not None and any(x["status"] != "rendered" for x in videos))


if __name__ == "__main__":
    raise SystemExit(main())
