"""Direct two-antenna positive controls for the near-field DN plan.

This deliberately bypasses all connectome/brain circuitry. Each trial runs in
its own process and uses the native experiments.flybody_wing.Fly adapter.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "near-field-validation" / "controls"
DT_S = 0.01
DURATION_S = 2.0
SPEED_M_S = 0.10
ANTENNA_SPAN_M = 0.0006
LAMBDA_M = 0.12
COMMAND_LIMIT_RAD_S = 2.5
ORACLE_CEILING_RAD_S = 1.5
START_M = np.array([0.0, 0.0, 1.4])
YAW0_RAD = 0.0
TARGET_RADIUS_M = 0.05
TARGET_BEARING_DEG = 60.0
ENTRY_RADIUS_M = 0.02


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def target_coordinates(angle_deg: float = TARGET_BEARING_DEG) -> dict[str, list[float]]:
    a = math.radians(angle_deg)
    return {
        "left": [TARGET_RADIUS_M * math.cos(a), TARGET_RADIUS_M * math.sin(a), float(START_M[2])],
        "right": [TARGET_RADIUS_M * math.cos(a), -TARGET_RADIUS_M * math.sin(a), float(START_M[2])],
    }


def run_trial(side: str, gain: float | None, controller: str = "antenna",
              angle_deg: float = TARGET_BEARING_DEG) -> dict:
    import flybody_wing

    targets = target_coordinates(angle_deg)
    source = np.asarray(targets[side], dtype=float)
    fly = flybody_wing.Fly(str(ROOT), START_M.copy(), YAW0_RAD)
    frames: list[dict] = []
    status = "completed"
    try:
        n_steps = int(round(DURATION_S / DT_S))
        for index in range(n_steps + 1):
            if fly.ended:
                status = "flybody_ended"
                break
            t_s = index * DT_S
            xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
            yaw = float(fly.yaw())
            lateral = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            half_span = ANTENNA_SPAN_M / 2.0
            left_tip = xyz + lateral * half_span
            right_tip = xyz - lateral * half_span
            left_sensor = math.exp(-float(np.linalg.norm(left_tip - source)) / LAMBDA_M)
            right_sensor = math.exp(-float(np.linalg.norm(right_tip - source)) / LAMBDA_M)
            denom = left_sensor + right_sensor
            contrast = (left_sensor - right_sensor) / denom if denom > 0.0 else 0.0
            if controller == "oracle_ceiling":
                command = ORACLE_CEILING_RAD_S if side == "left" else -ORACLE_CEILING_RAD_S
            else:
                assert gain is not None
                command = float(np.clip(gain * contrast, -COMMAND_LIMIT_RAD_S, COMMAND_LIMIT_RAD_S))
            left_distance = float(np.linalg.norm(xyz - np.asarray(targets["left"])))
            right_distance = float(np.linalg.norm(xyz - np.asarray(targets["right"])))
            frames.append({
                "t_s": t_s,
                "xyz_m": xyz.tolist(),
                "yaw_rad": yaw,
                "command_rad_s": command,
                "left_distance_m": left_distance,
                "right_distance_m": right_distance,
                "left_sensor": left_sensor,
                "right_sensor": right_sensor,
                "normalized_contrast": contrast,
            })
            if index < n_steps:
                fly.advance(SPEED_M_S, command, DT_S)
                if fly.ended:
                    status = "flybody_ended"
                    break
    finally:
        env = getattr(fly, "env", None)
        if callable(getattr(env, "close", None)):
            env.close()

    left_entry = next((f["t_s"] for f in frames if f["left_distance_m"] <= ENTRY_RADIUS_M), None)
    right_entry = next((f["t_s"] for f in frames if f["right_distance_m"] <= ENTRY_RADIUS_M), None)
    active_entry = left_entry if side == "left" else right_entry
    competing_entry = right_entry if side == "left" else left_entry
    success = active_entry is not None and (competing_entry is None or active_entry < competing_entry)
    return {
        "schema_version": 1,
        "experiment_id": "near-field-direct-antenna-positive-controls",
        "trial": {"odor_side": side, "gain": gain, "controller": controller,
                  "angle_deg": angle_deg, "seed": 7},
        "status": status,
        "targets_m": targets,
        "odor_source_m": source.tolist(),
        "metadata": {
            "start_m": START_M.tolist(), "yaw0_rad": YAW0_RAD,
            "target_bearing_deg": angle_deg,
            "duration_limit_s": DURATION_S, "dt_s": DT_S,
            "speed_m_s": SPEED_M_S, "antenna_span_m": ANTENNA_SPAN_M,
            "odor_decay_length_m": LAMBDA_M, "command_limit_rad_s": COMMAND_LIMIT_RAD_S,
            "entry_radius_3d_m": ENTRY_RADIUS_M,
            "sensor_model": "exp(-3d distance from antenna point to active point source / 0.12m)",
            "command_model": (
                "fixed correct-sign +/-1.5 rad/s from t=0; oracle mechanical ceiling, not brain"
                if controller == "oracle_ceiling"
                else "clip(gain * (left_sensor-right_sensor)/(left_sensor+right_sensor), +/-2.5 rad/s)"
            ),
            "oracle_mechanical_ceiling_not_brain": controller == "oracle_ceiling",
            "brain_or_connectome_used": False,
            "fly": "native experiments/flybody_wing.Fly imitation controller",
        },
        "result": {
            "success": bool(success),
            "active_first_entry_time_s": active_entry if success else None,
            "left_entry_time_s": left_entry,
            "right_entry_time_s": right_entry,
            "minimum_left_distance_m": min((f["left_distance_m"] for f in frames), default=None),
            "minimum_right_distance_m": min((f["right_distance_m"] for f in frames), default=None),
            "recorded_frames": len(frames),
        },
        "frames": frames,
    }


def write_trial(trial: dict, side: str, gain: float | None, controller: str = "antenna",
                angle_deg: float = TARGET_BEARING_DEG) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    if controller == "oracle_ceiling" and angle_deg == 30.0:
        stem = f"oracle-angle30-{side}"
    elif controller == "oracle_ceiling":
        stem = f"oracle-ceiling-{side}"
    else:
        stem = f"gain-{int(gain)}-{side}"
    path = OUT / f"{stem}.json"
    path.write_text(json.dumps(trial, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    result = trial["result"]
    line = (
        f"odor_side={side} controller={controller} gain={gain if gain is not None else 'n/a'} "
        f"status={trial['status']} success={result['success']} "
        f"left_min_m={_format_optional(result['minimum_left_distance_m'])} "
        f"right_min_m={_format_optional(result['minimum_right_distance_m'])} "
        f"left_entry_s={result['left_entry_time_s']} right_entry_s={result['right_entry_time_s']} "
        f"frames={result['recorded_frames']}\n"
    )
    (OUT / f"{stem}.log").write_text(line, encoding="utf-8")
    print(line, end="", flush=True)
    return path


def _format_optional(value: float | None) -> str:
    return "none" if value is None else f"{value:.6f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", choices=("left", "right"))
    parser.add_argument("--gain", type=float)
    parser.add_argument("--controller", choices=("antenna", "oracle_ceiling"), default="antenna")
    parser.add_argument("--angle-deg", type=float, choices=(30.0, 60.0), default=TARGET_BEARING_DEG)
    args = parser.parse_args()
    if args.trial:
        if args.controller == "antenna" and args.gain not in (1200.0, 2400.0):
            parser.error("--trial requires --gain 1200 or 2400")
        if args.controller == "oracle_ceiling" and args.gain is not None:
            parser.error("--controller oracle_ceiling does not accept --gain")
        trial = run_trial(args.trial, args.gain, args.controller, args.angle_deg)
        write_trial(trial, args.trial, args.gain, args.controller, args.angle_deg)
        return

    OUT.mkdir(parents=True, exist_ok=True)
    python = Path(sys.executable)
    outcomes = []
    for gain in (1200.0, 2400.0):
        batch = []
        for side in ("left", "right"):
            completed = subprocess.run(
                [str(python), str(Path(__file__).resolve()), "--trial", side, "--gain", str(int(gain))],
                cwd=ROOT, check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(f"trial process failed: gain={gain:g}, side={side}, rc={completed.returncode}")
            path = OUT / f"gain-{int(gain)}-{side}.json"
            trial = json.loads(path.read_text(encoding="utf-8"))
            outcomes.append({"gain": gain, "side": side, **trial["result"], "status": trial["status"]})
            batch.append(trial)
            if trial["status"] == "flybody_ended":
                break
        if any(t["status"] == "flybody_ended" for t in batch):
            break
        if gain == 1200.0 and all(t["result"]["success"] for t in batch) and len(batch) == 2:
            break
    if not any(row["status"] == "flybody_ended" for row in outcomes):
        for side in ("left", "right"):
            completed = subprocess.run(
                [str(python), str(Path(__file__).resolve()), "--trial", side, "--controller", "oracle_ceiling"],
                cwd=ROOT, check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(f"oracle ceiling trial process failed: side={side}, rc={completed.returncode}")
            trial = json.loads((OUT / f"oracle-ceiling-{side}.json").read_text(encoding="utf-8"))
            outcomes.append({"gain": None, "side": side, "controller": "oracle_ceiling",
                             **trial["result"], "status": trial["status"]})
            if trial["status"] == "flybody_ended":
                break
    summary = {
        "experiment_id": "near-field-direct-antenna-positive-controls",
        "component_attribution_only": True,
        "targets_m": target_coordinates(),
        "outcomes": outcomes,
        "gain_1200_both_sides_passed": all(
            row["success"] for row in outcomes if row["gain"] == 1200.0
        ) and sum(row["gain"] == 1200.0 for row in outcomes) == 2,
        "oracle_ceiling_label": "sustained correct signed 1.5 rad/s from t=0; mechanical ceiling, not brain",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"summary={OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
