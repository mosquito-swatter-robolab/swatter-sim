"""Simulation-only two-antenna virtual gas pilot (seed 107)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import banana_connectome as connectome
import banana_guard as guard
import flybody_wing
import flywire783
from antenna_steering import AntennaSteering
from banana_choice_gap import signed_surface_gap

SEED = 107
DT_S = 0.010
DURATION_S = 2.0
GAP_DT_S = 0.002
THRESHOLD_M = 0.020
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
PAIR_ID = "s107"


def encode_sensor_pair(left_normalized: float, right_normalized: float) -> tuple[float, float]:
    """Map two dimensionless antenna samples to legacy ORN rates (Hz).

    This intentionally accepts only the two normalized sensor readings; source,
    pose, distance, and target identity are unavailable to the encoder.
    """
    left = float(left_normalized)
    right = float(right_normalized)
    mean = 0.5 * (left + right)
    base = connectome.RATE_MIN_HZ + (connectome.RATE_MAX_HZ - connectome.RATE_MIN_HZ) * float(
        np.clip(mean / connectome.CONCENTRATION_SAT, 0.0, 1.0)
    )
    contrast = (left - right) / (left + right + 1e-12)
    drive = float(np.clip(contrast * connectome.CONTRAST_GAIN, -1.0, 1.0))
    left_hz = float(np.clip(base * (1.0 + drive), connectome.RATE_MIN_HZ, connectome.RATE_MAX_HZ))
    right_hz = float(np.clip(base * (1.0 - drive), connectome.RATE_MIN_HZ, connectome.RATE_MAX_HZ))
    return left_hz, right_hz


def sample_sensor_pair(xyz: np.ndarray, yaw: float, source: np.ndarray) -> tuple[float, float]:
    """Explicitly sample the legacy exponential plume at the two antenna tips."""
    lateral = np.asarray([-math.sin(yaw), math.cos(yaw), 0.0], dtype=float)
    half = connectome.ANTENNA_SEP_M * 0.5
    left = connectome._plume(np.asarray(xyz, dtype=float) + lateral * half, source)
    right = connectome._plume(np.asarray(xyz, dtype=float) - lateral * half, source)
    return float(left), float(right)


def validate_encoder_equivalence() -> None:
    """Check copied legacy conversion against the archived implementation."""
    source = np.asarray(guard.FRUIT, dtype=float)
    poses = (
        (source + np.array([0.18, 0.0, 0.0]), math.pi),
        (source + np.array([0.35, 0.08, 0.02]), 0.2),
        (source + np.array([0.12, -0.16, -0.01]), -1.1),
        (source + np.array([0.70, 0.03, 0.0]), 2.4),
    )
    for xyz, yaw in poses:
        for side in ("left", "right"):
            odor_source = source + np.array([0.0, -0.10 if side == "left" else 0.10, 0.0])
            sensors = sample_sensor_pair(xyz, yaw, odor_source)
            actual = np.asarray(encode_sensor_pair(*sensors), dtype=float)
            expected = np.asarray(connectome._firing_rates(xyz, yaw, odor_source, "legacy"), dtype=float)
            if not np.allclose(actual, expected, rtol=0.0, atol=1e-12):
                raise RuntimeError(f"two-sensor encoder does not match legacy conversion at {side} test pose")


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _append_log(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def _trial(root: Path, side: str, condition: str, output: Path) -> dict:
    fruit = np.asarray(guard.FRUIT, dtype=float)
    start = fruit + np.array([0.18, 0.0, 0.0])
    source = fruit + np.array([0.0, -0.10 if side == "left" else 0.10, 0.0])
    fruit_points = np.round(np.asarray(guard._banana_pts(), dtype=float), 6)
    surfaces = {
        "left": fruit_points + np.array([0.0, -0.10, 0.0]),
        "right": fruit_points + np.array([0.0, 0.10, 0.0]),
    }

    brain = flywire783.Brain(str(root), SEED, orn_types=ORN_TYPES)
    fly = flybody_wing.Fly(str(root), start, math.pi)
    steering = AntennaSteering()
    xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
    yaw = float(fly.yaw())
    previous_xyz = xyz.copy()
    minimum = {key: float(signed_surface_gap(xyz, points)) for key, points in surfaces.items()}
    entries = {key: (0.0 if value <= THRESHOLD_M else None) for key, value in minimum.items()}
    first_entry_s = 0.0 if any(value is not None for value in entries.values()) else None
    frames: list[dict] = []
    status = "running"
    log_path = output.with_suffix(".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        f"experiment=virtual-gas-two-sensor-pilot pair_id={PAIR_ID}-{side} "
        f"seed={SEED} side={side} condition={condition}\n",
        encoding="utf-8",
    )

    def record(t_s: float, raw_pair, used_pair, rates, left_counts, right_counts, cmd: float) -> None:
        current = np.asarray(fly.pos(), dtype=float).reshape(3)
        angle = float(fly.yaw())
        gaps = {key: float(signed_surface_gap(current, points)) for key, points in surfaces.items()}
        frames.append({
            "t_s": float(t_s),
            "xyz_m": current.tolist(),
            "yaw_rad": angle,
            "fly_qpos": np.asarray(fly.data.qpos, dtype=float).reshape(-1).tolist(),
            "sensor_raw_normalized_lr": [float(raw_pair[0]), float(raw_pair[1])],
            "sensor_used_normalized_lr": [float(used_pair[0]), float(used_pair[1])],
            "rates_applied_hz_lr": [float(rates[0]), float(rates[1])],
            "orn_spikes_left_per_cell": [int(value) for value in left_counts],
            "orn_spikes_right_per_cell": [int(value) for value in right_counts],
            "orn_rate_left_hz": float(brain.orn_rates[0]),
            "orn_rate_right_hz": float(brain.orn_rates[1]),
            "cmd_yaw_rate_rad_s": float(cmd),
            "surface_gap_m_lr": [gaps["left"], gaps["right"]],
        })

    def payload(current_status: str) -> dict:
        return {
            "schema_version": 1,
            "experiment_id": "virtual-gas-two-sensor-pilot",
            "pair_id": f"{PAIR_ID}-{side}",
            "seed": SEED,
            "side": side,
            "condition": condition,
            "metadata": {
                "dt_s": DT_S,
                "duration_limit_s": DURATION_S,
                "interpolation_dt_s": GAP_DT_S,
                "threshold_m": THRESHOLD_M,
                "source_xyz_m": source.tolist(),
                "start_xyz_m": start.tolist(),
                "banana_surface_xyz_m": {key: value.tolist() for key, value in surfaces.items()},
                "sensor_model": "left/right antenna sample of banana_connectome._plume exponential field",
                "sensor_units": "dimensionless normalized synthetic plume intensity; not ppm",
                "sensor_encoder": "legacy base/contrast/gain/clip copied from banana_connectome._firing_rates navigation=legacy",
                "legacy_constants": {
                    "antenna_sep_m": connectome.ANTENNA_SEP_M,
                    "plume_scale_m": connectome.PLUME_SCALE_M,
                    "concentration_sat": connectome.CONCENTRATION_SAT,
                    "contrast_gain": connectome.CONTRAST_GAIN,
                    "rate_min_hz": connectome.RATE_MIN_HZ,
                    "rate_max_hz": connectome.RATE_MAX_HZ,
                },
                "orn_types": list(ORN_TYPES),
                "references": {
                    "plume_and_legacy_encoder": "experiments/banana_connectome.py",
                    "initialization_and_geometry": "experiments/banana_choice.py",
                    "cider_orn_seed107": f"reports/dn-reversal/trials/heldout107-131/ORN/s107-{side}.json",
                },
            },
            "status": current_status,
            "result": {
                "entry_time_s": first_entry_s,
                "minimum_gap_m": minimum,
                "choice": _choice_from_entries(entries),
                "fly_ended": bool(getattr(fly, "ended", False)),
            },
            "frames": frames,
        }

    raw_pair = sample_sensor_pair(xyz, yaw, source)
    used_pair = raw_pair if condition == "actual" else (sum(raw_pair) / 2.0,) * 2
    rates = encode_sensor_pair(*used_pair)
    record(0.0, raw_pair, used_pair, rates, [0] * brain.nL, [0] * len(brain.orn_r), 0.0)
    _atomic_json(output, payload(status))

    for step in range(1, int(round(DURATION_S / DT_S)) + 1):
        raw_pair = sample_sensor_pair(xyz, yaw, source)
        used_pair = raw_pair if condition == "actual" else (sum(raw_pair) / 2.0,) * 2
        rates = encode_sensor_pair(*used_pair)
        before = np.asarray(brain.monitor.count, dtype=np.int64)[np.r_[brain.orn_l, brain.orn_r]].copy()
        brain.step(*rates, ms=10, read_orn=True)
        after = np.asarray(brain.monitor.count, dtype=np.int64)[np.r_[brain.orn_l, brain.orn_r]].copy()
        delta = after - before
        left_counts = delta[:brain.nL]
        right_counts = delta[brain.nL:]
        cmd = float(steering.step([brain.orn_rates[0]], [brain.orn_rates[1]], 1.0, DT_S))
        fly.advance(connectome.SPEED_M_S, cmd, DT_S)
        new_xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
        for substep in range(1, int(round(DT_S / GAP_DT_S)) + 1):
            fraction = substep / int(round(DT_S / GAP_DT_S))
            point = previous_xyz + (new_xyz - previous_xyz) * fraction
            t = (step - 1) * DT_S + fraction * DT_S
            for key, points in surfaces.items():
                gap = float(signed_surface_gap(point, points))
                minimum[key] = min(minimum[key], gap)
                if entries[key] is None and gap <= THRESHOLD_M:
                    entries[key] = t
        if first_entry_s is None and any(value is not None for value in entries.values()):
            first_entry_s = min(value for value in entries.values() if value is not None)
        record(step * DT_S, raw_pair, used_pair, rates, left_counts, right_counts, cmd)
        xyz = new_xyz
        yaw = float(fly.yaw())
        previous_xyz = new_xyz.copy()
        ended = getattr(fly, "ended", False)
        ended = bool(ended() if callable(ended) else ended)
        if ended:
            status = "flight_terminated"
            _append_log(log_path, f"flight_terminated at t={step * DT_S:.3f}s after {len(frames)} frames")
            break
        if step % 50 == 0:
            _atomic_json(output, payload("running"))
            print(f"{side}/{condition}: {step * DT_S:.2f}/{DURATION_S:.2f} s", flush=True)
            _append_log(log_path, f"progress t={step * DT_S:.3f}s frames={len(frames)} entry_time_s={first_entry_s}")

    if status == "running":
        status = "duration_reached"
    _atomic_json(output, payload(status))
    complete = status == "duration_reached" and len(frames) == int(round(DURATION_S / DT_S)) + 1
    _append_log(log_path, f"status={status} frames={len(frames)} expected_frames=201 complete={complete}")
    if not complete:
        raise RuntimeError(
            f"incomplete trial {side}/{condition}: status={status}, frames={len(frames)}, expected=201"
        )
    return payload(status)


def _choice_from_entries(entries: dict[str, float | None]) -> str:
    reached = [(side, value) for side, value in entries.items() if value is not None]
    if not reached:
        return "no_entry"
    earliest = min(float(value) for _, value in reached)
    winners = [side for side, value in reached if abs(float(value) - earliest) <= 1e-9]
    return "tie" if len(winners) > 1 else winners[0]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="run actual and equalized arms for one source side")
    run_parser.add_argument("--side", required=True, choices=("left", "right"))
    run_parser.add_argument("--root", type=Path, default=ROOT)
    run_parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "virtual-gas")
    args = parser.parse_args(argv)

    validate_encoder_equivalence()
    root = args.root.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for condition in ("actual", "equalized"):
        output = args.out_dir / f"s107-{args.side}-{condition}.json"
        result = _trial(root, args.side, condition, output)
        results.append({"condition": condition, "status": result["status"], "result": result["result"], "file": str(output)})
    print(json.dumps({"pair_id": f"{PAIR_ID}-{args.side}", "seed": SEED, "side": args.side, "runs": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
