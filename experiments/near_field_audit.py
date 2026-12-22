"""Read-only, independent audit of near-field positive-control and DN traces."""
from __future__ import annotations

import json
import math
import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports" / "near-field-validation"
CONTROLS = BASE / "controls"
DN_ROOT = BASE / "dn"
OUT = BASE / "audit.json"
DT_DEFAULT = 0.01
ENTRY_RADIUS_M = 0.02
SENSOR_LAMBDA_M = 0.12
ANTENNA_SPAN_M = 0.0006
SENSOR_TOL = 1e-12
DECODER_TOL = 1e-10


def _targets(doc: dict[str, Any]) -> dict[str, np.ndarray]:
    points = doc.get("targets_m") or doc.get("metadata", {}).get("scoring_points_xyz_m")
    if not points or not {"left", "right"}.issubset(points):
        raise ValueError("missing paired left/right scoring targets")
    return {side: np.asarray(points[side], dtype=float).reshape(3) for side in ("left", "right")}


def _frame_pose(frame: dict[str, Any]) -> tuple[np.ndarray, float]:
    return np.asarray(frame["xyz_m"], dtype=float).reshape(3), float(frame["yaw_rad"])


def _sensors(xyz: np.ndarray, yaw: float, source: np.ndarray) -> list[float]:
    lateral = np.asarray([-math.sin(yaw), math.cos(yaw), 0.0])
    half = ANTENNA_SPAN_M / 2.0
    return [
        math.exp(-float(np.linalg.norm(xyz + lateral * half - source)) / SENSOR_LAMBDA_M),
        math.exp(-float(np.linalg.norm(xyz - lateral * half - source)) / SENSOR_LAMBDA_M),
    ]


def _trajectory_score(frames: list[dict[str, Any]], targets: dict[str, np.ndarray], dt: float,
                      interpolation_dt: float | None) -> dict[str, Any]:
    minima = {side: math.inf for side in targets}
    entries: dict[str, float | None] = {side: None for side in targets}
    if not frames:
        return {"minimum_distance_m": {s: None for s in targets}, "first_entry_time_s": entries}
    points = [np.asarray(f["xyz_m"], dtype=float).reshape(3) for f in frames]
    times = [float(f.get("t_s", i * dt)) for i, f in enumerate(frames)]
    for i, current in enumerate(points):
        if i == 0 or interpolation_dt is None:
            samples = [(times[i], current)]
        else:
            previous = points[i - 1]
            start_t = times[i - 1]
            span = times[i] - start_t
            n = max(1, int(round(span / interpolation_dt)))
            samples = [(start_t + (j / n) * span, previous + (j / n) * (current - previous))
                       for j in range(1, n + 1)]
        for t, point in samples:
            for side, target in targets.items():
                distance = float(np.linalg.norm(point - target))
                minima[side] = min(minima[side], distance)
                if entries[side] is None and distance <= ENTRY_RADIUS_M:
                    entries[side] = t
    return {"minimum_distance_m": {s: (d if math.isfinite(d) else None) for s, d in minima.items()},
            "first_entry_time_s": entries}


def _mean_diff(frames: list[dict[str, Any]], key: str, t_max: float,
               subkey: str | None = None, include_t0: bool = False) -> float | None:
    vals = []
    for f in frames:
        t = float(f.get("t_s", 0.0))
        if (t < 0.0 or (t == 0.0 and not include_t0)) or t > t_max + 1e-12:
            continue
        value = f.get(key)
        if subkey is not None:
            value = (value or {}).get(subkey)
        if isinstance(value, (list, tuple)) and len(value) == 2:
            try:
                vals.append(float(value[0]) - float(value[1]))
            except (TypeError, ValueError):
                pass
    return float(np.mean(vals)) if vals else None


def _signal_differentials(frames: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for label, end in (("first_0_30s", 0.30), ("full_2s", 2.0)):
        block: dict[str, Any] = {
            "encoded_orn_hz_mean_left_minus_right": _mean_diff(frames, "rates_applied_hz_lr", end, include_t0=True),
            "measured_orn_hz_mean_left_minus_right": _mean_diff(frames, "orn_rate_lr_hz", end),
            "dn_pool_mean_left_minus_right": _mean_diff(frames, "pool_LR", end),
        }
        pn_names = sorted({name for f in frames for name in (f.get("pn_type_means") or {})})
        dn_names = sorted({name for f in frames for name in (f.get("dn_type_means") or {})})
        block["pn_type_mean_left_minus_right"] = {
            name: _mean_diff(frames, "pn_type_means", end, name) for name in pn_names
        }
        block["dn_type_mean_left_minus_right"] = {
            name: _mean_diff(frames, "dn_type_means", end, name) for name in dn_names
        }
        result[label] = block
    return result


def _command_and_yaw(frames: list[dict[str, Any]], dt: float, is_dn: bool) -> dict[str, Any]:
    out = {}
    for label, end in (("first_0_30s", 0.30), ("full_2s", 2.0)):
        selected = [(i, f) for i, f in enumerate(frames) if float(f.get("t_s", i * dt)) <= end + 1e-12]
        if not selected:
            out[label] = {"command_impulse_rad": None, "yaw_start_rad": None,
                          "yaw_end_rad": None, "yaw_change_rad": None}
            continue
        if is_dn:
            # DN commands are computed from this frame's neural state and stored
            # at the interval end; t=0 is only a zero placeholder.
            commands = [float(f.get("cmd_yaw_rate_rad_s", f.get("command_rad_s", 0.0)))
                        for i, f in selected if i > 0]
        else:
            # Direct-control commands are sampled at the interval start and act
            # until the following frame; omit a command stamped exactly at the window end.
            commands = [float(f.get("cmd_yaw_rate_rad_s", f.get("command_rad_s", 0.0)))
                        for i, f in selected if float(f.get("t_s", i * dt)) < end - 1e-12]
        y0 = float(selected[0][1]["yaw_rad"])
        y1 = float(selected[-1][1]["yaw_rad"])
        out[label] = {"command_impulse_rad": float(sum(commands) * dt),
                      "yaw_start_rad": y0, "yaw_end_rad": y1,
                      "yaw_delta_unwrapped_rad": y1 - y0,
                      "yaw_change_wrapped_rad": (y1 - y0 + math.pi) % (2 * math.pi) - math.pi}
    return out


def _audit_doc(path: Path, doc: dict[str, Any]) -> dict[str, Any]:
    frames = doc.get("frames") or []
    meta = doc.get("metadata", {})
    is_dn = doc.get("experiment_id") == "near-field-dn"
    dt = float(meta.get("dt_s", DT_DEFAULT))
    targets = _targets(doc)
    trajectory = _trajectory_score(frames, targets, dt,
                                   float(meta["interpolation_dt_s"]) if is_dn and meta.get("interpolation_dt_s") else None)
    source = meta.get("source_xyz_m") if is_dn else doc.get("odor_source_m")
    sensor_errors = []
    if source is not None:
        source_xyz = np.asarray(source, dtype=float).reshape(3)
        for i, frame in enumerate(frames):
            recorded = frame.get("sensor_raw_normalized_lr") if is_dn else [frame.get("left_sensor"), frame.get("right_sensor")]
            if not isinstance(recorded, (list, tuple)) or len(recorded) != 2 or any(v is None for v in recorded):
                continue
            pose = frames[i - 1] if is_dn and i > 0 else frame
            xyz, yaw = _frame_pose(pose)
            predicted = _sensors(xyz, yaw, source_xyz)
            sensor_errors.extend(abs(float(recorded[j]) - predicted[j]) for j in range(2))
    elif is_dn and doc.get("condition") == "blank":
        for frame in frames:
            recorded = frame.get("sensor_raw_normalized_lr")
            if isinstance(recorded, (list, tuple)) and len(recorded) == 2:
                sensor_errors.extend(abs(float(v)) for v in recorded)
    sensor_audit = {"checked_values": len(sensor_errors),
                    "max_abs_error": max(sensor_errors) if sensor_errors else None,
                    "pass": bool(sensor_errors) and max(sensor_errors) <= SENSOR_TOL}

    decoder_errors = []
    decoder_audit: dict[str, Any] | None = None
    if is_dn:
        tau = float(meta.get("decoder", {}).get("tau_s", 0.1))
        gain = float(meta.get("decoder", {}).get("gain", 3.5))
        limit = float(meta.get("decoder", {}).get("limit_rad_s", 1.5))
        state = 0.0
        for i, frame in enumerate(frames):
            if i == 0:
                predicted_cmd = 0.0
            else:
                pool = frame.get("pool_LR", [0.0, 0.0])
                left, right = float(pool[0]), float(pool[1])
                den = left + right
                raw = (left - right) / den if den > 0 else 0.0
                alpha = dt / (tau + dt) if tau + dt > 0 else 1.0
                state += alpha * (raw - state)
                predicted_cmd = max(-limit, min(limit, gain * state))
            recorded_cmd = frame.get("cmd_yaw_rate_rad_s", frame.get("command_rad_s"))
            if recorded_cmd is not None:
                decoder_errors.append(abs(float(recorded_cmd) - predicted_cmd))
        decoder_audit = {"checked_frames": len(decoder_errors),
                         "max_abs_error_rad_s": max(decoder_errors) if decoder_errors else None,
                         "pass": bool(decoder_errors) and max(decoder_errors) <= DECODER_TOL}

    trial = doc.get("trial", {})
    status = str(doc.get("status", "unknown"))
    observed: dict[str, Any] = {
        "source_file": path.relative_to(ROOT).as_posix(), "experiment_id": doc.get("experiment_id"),
        "trial_id": doc.get("trial_id", path.stem), "seed": doc.get("seed"),
        "condition": doc.get("condition", trial.get("odor_side")), "status": status,
        "recorded_frames": len(frames), "trajectory_recomputed": trajectory,
        "stored_result": doc.get("result", {}), "sensor_audit": sensor_audit,
        "command_and_yaw": _command_and_yaw(frames, dt, is_dn),
    }
    recorded_result = doc.get("result", {})
    expected_frames = recorded_result.get("expected_frames")
    if expected_frames is None:
        expected_frames = int(round(float(meta.get("duration_limit_s", 2.0)) / dt)) + 1
    recorded_minimum = recorded_result.get("minimum_distance_m")
    if recorded_minimum is None:
        recorded_minimum = {"left": recorded_result.get("minimum_left_distance_m"),
                            "right": recorded_result.get("minimum_right_distance_m")}
    recorded_entries = recorded_result.get("entry_time_s_by_side")
    if recorded_entries is None:
        recorded_entries = {"left": recorded_result.get("left_entry_time_s"),
                            "right": recorded_result.get("right_entry_time_s")}
    comparison = {"frame_count_expected": expected_frames,
                  "frame_count_matches": expected_frames is None or len(frames) == int(expected_frames),
                  "minimum_distance_m_abs_error": {}, "entry_time_s_matches": {}}
    for side in ("left", "right"):
        stored_min = recorded_minimum.get(side) if isinstance(recorded_minimum, dict) else None
        recomputed_min = trajectory["minimum_distance_m"][side]
        comparison["minimum_distance_m_abs_error"][side] = (
            abs(float(stored_min) - float(recomputed_min)) if stored_min is not None and recomputed_min is not None else None
        )
        stored_entry = recorded_entries.get(side) if isinstance(recorded_entries, dict) else None
        recomputed_entry = trajectory["first_entry_time_s"][side]
        comparison["entry_time_s_matches"][side] = (
            (stored_entry is None and recomputed_entry is None)
            or (stored_entry is not None and recomputed_entry is not None
                and abs(float(stored_entry) - float(recomputed_entry)) <= 1e-9)
        )
    comparison["minimum_distances_match"] = all(
        v is not None and v <= 1e-9 for v in comparison["minimum_distance_m_abs_error"].values()
    )
    comparison["entries_match"] = all(comparison["entry_time_s_matches"].values())
    observed["stored_result_consistency"] = comparison
    if is_dn:
        observed["decoder_audit"] = decoder_audit
        observed["mean_left_minus_right_differentials"] = _signal_differentials(frames)
        if doc.get("condition") == "blank":
            values = [np.asarray(f.get("rates_applied_hz_lr", []), dtype=float) for f in frames]
            errors = [float(np.max(np.abs(v - np.array([20.0, 20.0]))))
                      for v in values if v.shape == (2,)]
            observed["blank_encoder_audit"] = {
                "expected_rate_hz_lr": [20.0, 20.0],
                "checked_frames": len(errors),
                "max_abs_error_hz": max(errors) if errors else None,
                "all_frames_encode_20_hz_each_side": bool(errors) and max(errors) <= 1e-9,
            }
    if trial.get("controller") == "oracle_ceiling":
        commands = [float(f.get("command_rad_s", 0.0)) for f in frames]
        errors = [abs(abs(c) - 1.5) for c in commands]
        observed["oracle_ceiling_command_audit"] = {
            "expected_abs_command_rad_s": 1.5,
            "min_abs_command_rad_s": min(map(abs, commands)) if commands else None,
            "max_abs_command_rad_s": max(map(abs, commands)) if commands else None,
            "max_abs_error_rad_s": max(errors) if errors else None,
            "all_frames_match": bool(commands) and max(errors) <= 1e-12 and all(
                c > 0 if trial.get("odor_side") == "left" else c < 0 for c in commands
            ),
        }
    return observed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="write a provisional audit with running or missing pre-registered trials")
    args = parser.parse_args()
    audited: list[dict[str, Any]] = []
    dropped: list[dict[str, str]] = []
    candidates = sorted(CONTROLS.glob("*.json")) + sorted(DN_ROOT.rglob("*.json"))
    for path in candidates:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            dropped.append({"source_file": path.relative_to(ROOT).as_posix(), "reason": f"invalid_json: {exc}"})
            continue
        experiment_id = doc.get("experiment_id")
        if experiment_id not in ("near-field-dn", "near-field-direct-antenna-positive-controls"):
            continue
        if experiment_id == "near-field-direct-antenna-positive-controls" and not isinstance(doc.get("trial"), dict):
            continue  # collection summary, not a trial trace
        meta = doc.get("metadata", {})
        plume_lambda = meta.get("odor_decay_length_m")
        if plume_lambda is None:
            plume_text = meta.get("sensor_encoder", {}).get("plume", "")
            match = re.search(r"/\s*([0-9]+(?:\.[0-9]+)?)\s*m", str(plume_text))
            if match:
                plume_lambda = float(match.group(1))
        if plume_lambda is None and path.parent.name == "pilot_scale050":
            plume_lambda = 0.50
        pilot_scale050 = path.parent.name == "pilot_scale050" or (
            plume_lambda is not None and not math.isclose(float(plume_lambda), SENSOR_LAMBDA_M, rel_tol=0.0, abs_tol=1e-12)
        )
        if pilot_scale050:
            reason = (
                f"excluded pilot with {float(plume_lambda):g}m plume decay length; expected {SENSOR_LAMBDA_M:g}m "
                "(source range remains 0.05m)"
                if plume_lambda is not None else "excluded pilot_scale050 dataset"
            )
            dropped.append({"source_file": path.relative_to(ROOT).as_posix(), "reason": reason})
            continue
        if not doc.get("frames"):
            dropped.append({"source_file": path.relative_to(ROOT).as_posix(), "reason": "no recorded frames"})
            continue
        try:
            audited.append(_audit_doc(path, doc))
        except Exception as exc:
            dropped.append({"source_file": path.relative_to(ROOT).as_posix(), "reason": f"audit_error: {type(exc).__name__}: {exc}"})

    status_counts: dict[str, int] = {}
    for item in audited:
        status_counts[item["status"]] = status_counts.get(item["status"], 0) + 1
    running = [item["source_file"] for item in audited if item["status"] == "running"]
    required = {
        *(f"reports/near-field-validation/controls/{name}.json" for name in (
            "gain-1200-left", "gain-1200-right", "oracle-ceiling-left", "oracle-ceiling-right",
            "oracle-angle30-left", "oracle-angle30-right")),
        *(f"reports/near-field-validation/dn/angle60/s{seed}-{condition}-r1.json"
          for seed in (307, 311, 313) for condition in ("left", "right", "blank")),
        *(f"reports/near-field-validation/dn/angle30/s{seed}-{condition}-r1.json"
          for seed in (311, 313) for condition in ("left", "right", "blank")),
    }
    found = {item["source_file"] for item in audited}
    missing = sorted(required - found)
    if (running or missing) and not args.allow_incomplete:
        print(f"audit not written: running={running}; missing_required={missing}")
        raise SystemExit(2)
    report = {
        "audit_version": 1,
        "read_only_inputs": True,
        "score_definition": "3D center-to-center distance <= 0.02m; paired left/right points",
        "sensor_definition": "two antenna points 0.0006m apart; exp(-3D distance/0.12m)",
        "summary": {"audited_trials": len(audited), "dropped_trials": len(dropped), "status_counts": status_counts,
                    "required_trial_count": len(required), "missing_required_trials": missing,
                    "running_trials": running},
        "dropped_trials": dropped,
        "trials": audited,
    }
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"audited={len(audited)} dropped={len(dropped)} status_counts={status_counts} output={OUT}")


if __name__ == "__main__":
    main()
