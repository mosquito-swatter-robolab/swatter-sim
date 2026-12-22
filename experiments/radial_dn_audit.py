"""Independent numeric audit for radial DNa15 flight reports.

Reads reports/radial-dn/s{107,173}-{left,right}.json and writes JSON/CSV
summaries under reports/radial-dn/audit/. This does not launch a trial.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "radial-dn"
AUDIT = REPORTS / "audit"
SEEDS = (107, 173)
SIDES = ("left", "right")
THRESHOLD_M = 0.02
DT_AUDIT = 0.002
DT_COMMAND = 0.01


def _surface_gap(point: np.ndarray, points: np.ndarray) -> float:
    points = np.asarray(points, dtype=float)
    point = np.asarray(point, dtype=float)
    if len(points) == 0:
        return math.inf
    if len(points) == 1:
        distance = float(np.linalg.norm(point - points[0]))
    else:
        a, ab = points[:-1], points[1:] - points[:-1]
        denom = np.einsum("ij,ij->i", ab, ab)
        t = np.divide(np.einsum("ij,ij->i", point - a, ab), denom,
                      out=np.zeros_like(denom), where=denom > 0)
        closest = a + np.clip(t, 0, 1)[:, None] * ab
        distance = float(np.linalg.norm(point - closest, axis=1).min())
    return distance - 0.0085 - 0.0015


def _interp(frames: list[dict[str, Any]], key: str, times: np.ndarray) -> np.ndarray:
    source_t = np.asarray([float(f["t_s"]) for f in frames])
    values = np.asarray([f[key] for f in frames], dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    return np.column_stack([np.interp(times, source_t, values[:, j]) for j in range(values.shape[1])])


def _required(frame: dict[str, Any], key: str, trial: str) -> Any:
    if key not in frame:
        raise ValueError(f"{trial}: recorded frame missing required field {key!r}")
    return frame[key]


def _crossing_time(times: np.ndarray, gaps: np.ndarray) -> float | None:
    hit = np.flatnonzero(gaps <= THRESHOLD_M)
    if hit.size == 0:
        return None
    return float(times[int(hit[0])])


def _decoder_command(frames: list[dict[str, Any]], payload: dict[str, Any]) -> list[float]:
    metadata = payload["metadata"]
    decoder = metadata.get("decoder")
    if not isinstance(decoder, dict):
        raise ValueError("metadata.decoder is required to reconstruct command")
    try:
        tau, gain, limit = (float(decoder[k]) for k in ("tau_s", "gain", "limit"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("metadata.decoder must record tau_s, gain, and limit") from exc
    dt = float(metadata["dt_s"])
    if not math.isclose(dt, DT_COMMAND, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"expected recorded command interval {DT_COMMAND}s, got {dt}s")
    state = 0.0
    result = []
    for frame in frames:
        pooled = _required(frame, "pool_LR", str(payload["trial_id"]))
        left, right = map(float, pooled)
        den = left + right
        raw = (left - right) / den if den > 0 else 0.0
        state += dt / (tau + dt) * (raw - state)
        result.append(max(-limit, min(limit, gain * state)))
    return result


def _unwrap_degrees(yaw: np.ndarray) -> np.ndarray:
    return np.rad2deg(np.unwrap(np.asarray(yaw, dtype=float)))


def _load_trial(seed: int, side: str) -> dict[str, Any]:
    path = REPORTS / f"s{seed}-{side}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    frames = payload["frames"]
    if not isinstance(frames, list) or len(frames) < 2:
        raise ValueError(f"{path}: expected at least two frames")
    return payload


def _summarize(seed: int, side: str, payload: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    frames = payload["frames"]
    times_src = np.asarray([float(f["t_s"]) for f in frames])
    if np.any(np.diff(times_src) <= 0):
        raise ValueError(f"seed {seed} {side}: frame times must increase")
    end_t = float(times_src[-1])
    if not math.isclose(times_src[0], 0.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"seed {seed} {side}: recorded frames must begin at t=0")
    if len(times_src) > 1 and not np.allclose(np.diff(times_src), DT_COMMAND, rtol=0.0, atol=1e-12):
        raise ValueError(f"seed {seed} {side}: expected uniform 10 ms frames")
    times = np.arange(0.0, end_t + DT_AUDIT * 0.5, DT_AUDIT)
    xyz = _interp(frames, "xyz_m", times)
    yaw = _interp(frames, "yaw_rad", times).ravel()
    trial_id = str(payload["trial_id"])
    metadata = payload["metadata"]
    if not math.isclose(float(metadata["interpolation_dt_s"]), DT_AUDIT, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{trial_id}: expected 2 ms recorded surface interpolation interval")
    if not math.isclose(float(metadata["threshold_m"]), THRESHOLD_M, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{trial_id}: expected recorded 2 cm entry threshold")
    surfaces = metadata["banana_surface_xyz_m"]
    if not surfaces:
        # The radial trial records surfaces by anatomical side in metadata.
        raise ValueError(f"seed {seed} {side}: missing banana_surface_xyz_m")
    gaps = np.column_stack([[_surface_gap(p, np.asarray(surfaces[s], dtype=float)) for p in xyz]
                            for s in SIDES])
    entries = {s: _crossing_time(times, gaps[:, i]) for i, s in enumerate(SIDES)}
    minima = {s: float(np.min(gaps[:, i])) for i, s in enumerate(SIDES)}
    target = entries.get(side)
    cutoff = min((t for t in entries.values() if t is not None), default=end_t)
    command = _decoder_command(frames, payload)
    recorded = np.asarray([float(_required(f, "cmd_yaw_rate_rad_s", trial_id)) for f in frames])
    command_error = float(np.max(np.abs(np.asarray(command) - recorded)))
    # Frame series: means/counts by side for ORN, individual PN cell types, and DN type pool.
    orn = np.column_stack((
        [float(_required(f, "orn_rate_left_hz", trial_id)) for f in frames],
        [float(_required(f, "orn_rate_right_hz", trial_id)) for f in frames],
    ))
    if not all(isinstance(f.get("pn_type_means"), dict) for f in frames):
        raise ValueError(f"{trial_id}: missing pn_type_means in a recorded frame")
    if not all(isinstance(f.get("dn_type_means"), dict) for f in frames):
        raise ValueError(f"{trial_id}: missing dn_type_means in a recorded frame")
    pn_names = sorted(set().union(*(f["pn_type_means"].keys() for f in frames)))
    dn_names = sorted(set().union(*(f["dn_type_means"].keys() for f in frames)))
    series: dict[str, np.ndarray] = {"orn": orn}
    for name in pn_names:
        series[f"pn:{name}"] = np.asarray([_required(f["pn_type_means"], name, trial_id) for f in frames], dtype=float)
    for name in dn_names:
        series[f"dn:{name}"] = np.asarray([_required(f["dn_type_means"], name, trial_id) for f in frames], dtype=float)
    dn_pool = np.asarray([_required(f, "pool_LR", trial_id) for f in frames], dtype=float)
    series["dn_pool"] = dn_pool
    sensor = np.asarray([_required(f, "sensor_raw_normalized_lr", trial_id) for f in frames], dtype=float)
    contrast_src = np.divide(dn_pool[:, 0] - dn_pool[:, 1], dn_pool.sum(axis=1),
                             out=np.zeros(len(dn_pool)), where=dn_pool.sum(axis=1) > 0)
    contrast = np.interp(times, times_src, contrast_src)
    yaw_unwrapped_deg = _unwrap_degrees(np.asarray([float(_required(f, "yaw_rad", trial_id)) for f in frames]))
    world_y = np.asarray([float(f["xyz_m"][1]) for f in frames])
    lateral_left_cm = -100.0 * world_y
    sensor_diff = sensor[:, 0] - sensor[:, 1]
    orn_diff = orn[:, 0] - orn[:, 1]

    def average(values: np.ndarray, mask: np.ndarray) -> Any:
        if not np.any(mask):
            return None
        value = np.mean(values[mask], axis=0)
        return float(value) if np.ndim(value) == 0 else np.asarray(value).tolist()

    def make_window(window_name: str, start: float, stop: float) -> dict[str, Any]:
        # Samples are (start, stop]; the recorded frame at start is the baseline.
        sample_mask = (times_src > start + 1e-12) & (times_src <= stop + 1e-12)
        row: dict[str, Any] = {
            "seed": seed, "side": side, "window": window_name,
            "start_s": float(start), "stop_s": float(stop), "duration_s": float(stop - start),
            "baseline_frame_t_s": float(start),
            "sample_count": int(sample_mask.sum()),
            "orn_type_measurement_status": "not_recorded_by_trial_writer",
            "raw_sensor_left_mean": average(sensor[:, 0], sample_mask),
            "raw_sensor_right_mean": average(sensor[:, 1], sample_mask),
            "raw_sensor_left_minus_right_mean": average(sensor_diff, sample_mask),
            "orn_rate_left_hz_mean": average(orn[:, 0], sample_mask),
            "orn_rate_right_hz_mean": average(orn[:, 1], sample_mask),
            "orn_rate_left_minus_right_hz_mean": average(orn_diff, sample_mask),
            "dn_pool_left_mean": average(dn_pool[:, 0], sample_mask),
            "dn_pool_right_mean": average(dn_pool[:, 1], sample_mask),
            "dn_pool_left_minus_right_mean": average(dn_pool[:, 0] - dn_pool[:, 1], sample_mask),
            "dn_normalized_contrast_mean": average(contrast_src, sample_mask),
            "integrated_command_rad": 0.0,
        }
        for name in pn_names:
            values = series[f"pn:{name}"]
            row[f"pn_{name}_left_mean"] = average(values[:, 0], sample_mask)
            row[f"pn_{name}_right_mean"] = average(values[:, 1], sample_mask)
            row[f"pn_{name}_left_minus_right_mean"] = average(values[:, 0] - values[:, 1], sample_mask)
        for name in dn_names:
            values = series[f"dn:{name}"]
            row[f"dn_{name}_left_mean"] = average(values[:, 0], sample_mask)
            row[f"dn_{name}_right_mean"] = average(values[:, 1], sample_mask)
            row[f"dn_{name}_left_minus_right_mean"] = average(values[:, 0] - values[:, 1], sample_mask)

        # Writer stores each command at the frame reached after applying it;
        # integrate each recorded command over its preceding 10 ms interval.
        command_integral = 0.0
        for i in range(1, len(times_src)):
            interval_start, interval_end = times_src[i - 1], times_src[i]
            overlap = max(0.0, min(stop, interval_end) - max(start, interval_start))
            command_integral += float(recorded[i]) * overlap
        row["integrated_command_rad"] = command_integral
        row["integrated_command_deg"] = math.degrees(command_integral)
        yaw_start = float(np.interp(start, times_src, yaw_unwrapped_deg))
        yaw_stop = float(np.interp(stop, times_src, yaw_unwrapped_deg))
        y_start = float(np.interp(start, times_src, lateral_left_cm))
        y_stop = float(np.interp(stop, times_src, lateral_left_cm))
        row["actual_yaw_change_deg"] = yaw_stop - yaw_start
        row["actual_yaw_start_unwrapped_deg"] = yaw_start
        row["actual_yaw_end_unwrapped_deg"] = yaw_stop
        row["lateral_left_displacement_cm"] = y_stop - y_start
        return row

    rows: list[dict[str, Any]] = []
    # Non-overlapping 100 ms windows over the full recorded duration.
    n_bins = int(math.ceil(end_t / 0.1 - 1e-12))
    for index in range(n_bins):
        start = round(index * 0.1, 10)
        stop = min(round((index + 1) * 0.1, 10), end_t)
        rows.append(make_window(f"bin_{start:.1f}_{stop:.1f}s", start, stop))
    for upper in (0.2, 0.5, 1.0):
        if end_t + 1e-12 >= upper:
            rows.append(make_window(f"cumulative_0_{upper:.1f}s", 0.0, upper))
    pre_entry_name = "complete_pre_entry" if any(value is not None for value in entries.values()) else "complete_run_no_entry"
    rows.append(make_window(pre_entry_name, 0.0, cutoff))
    result = {
        "seed": seed, "side": side, "status": payload["status"],
        "frame_count": len(frames), "audit_dt_s": DT_AUDIT,
        "surface_first_entry_s": entries, "surface_minimum_gap_m": minima,
        "target_entry_s": target, "first_choice_side": min((s for s in SIDES if entries[s] is not None), key=lambda s: entries[s], default=None),
        "pre_entry_cutoff_s": cutoff, "recomputed_command_max_abs_error_rad_s": command_error,
        "raw_sensor_difference_mean": float(np.mean(sensor[:, 0] - sensor[:, 1])),
        "orn_lr_mean": np.mean(orn, axis=0).tolist(),
        "orn_left_minus_right_mean": float(np.mean(orn[:, 0] - orn[:, 1])),
        "orn_measurement_units": "per-side mean ORN firing rate (Hz); writer does not record ORN type-specific spike counts",
        "orn_type_lr_mean": None,
        "orn_type_measurement_status": "not_recorded_by_trial_writer",
        "pn_type_lr_mean": {name: np.mean(series[f"pn:{name}"], axis=0).tolist() for name in pn_names},
        "pn_type_left_minus_right_mean": {name: float(np.mean(series[f"pn:{name}"][:, 0] - series[f"pn:{name}"][:, 1])) for name in pn_names},
        "dn_type_lr_mean": {name: np.mean(series[f"dn:{name}"], axis=0).tolist() for name in dn_names},
        "dn_type_left_minus_right_mean": {name: float(np.mean(series[f"dn:{name}"][:, 0] - series[f"dn:{name}"][:, 1])) for name in dn_names},
        "dn_pool_lr_mean": np.mean(dn_pool, axis=0).tolist(),
        "dn_pool_left_minus_right_mean": float(np.mean(dn_pool[:, 0] - dn_pool[:, 1])),
        "dn_normalized_contrast_mean": float(np.mean(contrast)),
        "recorded_series": {
            "t_s": times_src.tolist(),
            "sensor_raw_difference_lr": (sensor[:, 0] - sensor[:, 1]).tolist(),
            "orn_rate_hz_lr": orn.tolist(),
            "dn_pool_LR": dn_pool.tolist(),
            "recomputed_cmd_yaw_rate_rad_s": command,
            "recorded_cmd_yaw_rate_rad_s": recorded.tolist(),
            "yaw_rad": [float(_required(f, "yaw_rad", trial_id)) for f in frames],
        },
        "pathway_interpretation": "PN types are reported individually; parallel PN activity does not establish a serial PN-to-DN pathway.",
    }
    result["window_metrics"] = rows
    return result, rows


def audit(output_dir: Path = AUDIT) -> tuple[Path, Path]:
    results, window_rows = [], []
    payloads = []
    for seed in SEEDS:
        for side in SIDES:
            payload = _load_trial(seed, side)
            result_data = payload.get("result")
            if (payload.get("status") != "duration_reached" or len(payload["frames"]) != 501
                    or not isinstance(result_data, dict) or result_data.get("complete") is not True
                    or result_data.get("recorded_frames") != 501):
                raise ValueError(
                    f"s{seed}-{side}: official audit requires status=duration_reached, "
                    "complete=true, and exactly 501 frames"
                )
            payloads.append((seed, side, payload))
    for seed, side, payload in payloads:
        result, rows = _summarize(seed, side, payload)
        results.append(result)
        window_rows.extend(rows)
    paired = []
    by_key = {(r["seed"], r["side"]): r for r in results}
    for seed in SEEDS:
        left, right = by_key[(seed, "left")], by_key[(seed, "right")]
        paired.append({"seed": seed, "entry_time_left_minus_right_s":
                       None if left["target_entry_s"] is None or right["target_entry_s"] is None else left["target_entry_s"] - right["target_entry_s"],
                       "minimum_target_gap_left_minus_right_m": left["surface_minimum_gap_m"]["left"] - right["surface_minimum_gap_m"]["right"],
                       "left_target_entry_s": left["target_entry_s"], "right_target_entry_s": right["target_entry_s"]})
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "radial-dn-audit.json"
    csv_path = output_dir / "radial-dn-audit.csv"
    json_path.write_text(json.dumps({"trials": results, "paired_sides": paired}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    columns = sorted(set().union(*(row.keys() for row in window_rows)))
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(window_rows)
    return json_path, csv_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=AUDIT)
    args = parser.parse_args(argv)
    json_path, csv_path = audit(args.output_dir)
    print(f"json={json_path}")
    print(f"csv={csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
