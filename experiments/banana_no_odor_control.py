"""Matched sensory-input-silenced control for the upwind banana experiment."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import brian2 as brian
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import banana_guard as g
import flybody_wing
import flywire783

SEED = 7
DURATION_S = 4.0
SAMPLE_DT_S = 0.010
INITIAL_YAW_RAD = math.pi + 0.45
BANANA_RADIUS_M = 0.0085


def _point_segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    delta = b - a
    denom = float(np.dot(delta, delta))
    fraction = 0.0 if denom == 0.0 else float(np.clip(np.dot(point - a, delta) / denom, 0.0, 1.0))
    return float(np.linalg.norm(point - (a + fraction * delta)))


def _fly_capsule_gap(point: np.ndarray, banana_points: list[np.ndarray]) -> float:
    centerline = min(
        _point_segment_distance(point, a, b)
        for a, b in zip(banana_points[:-1], banana_points[1:])
    )
    return centerline - (BANANA_RADIUS_M + g.FLY_R)


def run() -> dict:
    fruit = np.asarray(g.FRUIT, dtype=float)
    start = np.array([g.START_X, fruit[1], fruit[2]], dtype=float)
    banana_points = [np.asarray(point, dtype=float) for point in g._banana_pts()]

    # Test the actual upstream-derived Brian network at rest with its native zero-rate ORN input.
    rest_brain = flywire783.Brain(str(ROOT), SEED)
    initial_orn_rates_hz = np.asarray(rest_brain.inp.rates[:] / brian.Hz, dtype=float)
    rest_brain.net.run(50 * brian.ms, namespace={})
    rest_total_spikes = int(np.asarray(rest_brain.monitor.count, dtype=np.int64).sum())
    assert np.all(initial_orn_rates_hz == 0.0)
    assert rest_total_spikes == 0, f"unforced Brian rest emitted {rest_total_spikes} spikes"

    # The flight trial's sensory input is silenced. The remaining zero-spike steps are analytical:
    # zero ORN rate cannot create spikes, so filtered PN sum/difference, gate, and yaw correction stay 0.
    fly = flybody_wing.Fly(str(ROOT), start, INITIAL_YAW_RAD)
    start_position = np.asarray(fly.pos(), dtype=float).copy()
    starting_gap = _fly_capsule_gap(start_position, banana_points)
    samples = [{"time_s": 0.0, "position_xyz_m": start_position.tolist(), "surface_gap_m": starting_gap}]
    n_steps = int(round(DURATION_S / SAMPLE_DT_S))
    analytical_steps = 0
    for index in range(1, n_steps + 1):
        # Upwind controller under zero odor: filtered PN L/R=0, gate=0, bilateral correction=0.
        fly.advance(0.0, 0.0, SAMPLE_DT_S)
        if fly.ended:
            break
        analytical_steps += 1
        if index % 1 == 0:
            pos = np.asarray(fly.pos(), dtype=float).copy()
            gap = _fly_capsule_gap(pos, banana_points)
            samples.append({"time_s": index * SAMPLE_DT_S, "position_xyz_m": pos.tolist(), "surface_gap_m": gap})

    min_sample = min(samples, key=lambda item: item["surface_gap_m"])
    actual_duration = float(samples[-1]["time_s"])
    complete = abs(actual_duration - DURATION_S) <= 1e-9 and not fly.ended
    return {
        "metadata": {
            "experiment": "banana-upwind-no-odor-control",
            "interpretation": "sensory_input_silenced",
            "seed": SEED,
            "duration_requested_s": DURATION_S,
            "duration_actual_s": actual_duration,
            "sample_dt_s": SAMPLE_DT_S,
            "wind": "constant +X; upwind direction is -X (controller gate is zero in this control)",
            "start_xyz_m": start_position.tolist(),
            "initial_yaw_rad": INITIAL_YAW_RAD,
            "flight_model": "flybody_wing.Fly with pretrained Flybody policy and actual MuJoCo flight physics",
            "control_logic": "zero odor drive -> zero ORN input -> zero PN filter -> exactly zero gate and bilateral correction; fly.advance(0,0,0.01)",
            "rest_state_verification": {
                "network": "upstream-derived FlyWire/Brian network via flywire783.Brain",
                "original_rest_initialization": "model params set eq_rst='v = v_rst; g = 0*mV'; input is Brian PoissonGroup at 0 Hz on every ORN",
                "initial_orn_rates_hz_unique": sorted(set(float(x) for x in initial_orn_rates_hz)),
                "unforced_observation_s": 0.05,
                "unforced_total_spikes": rest_total_spikes,
            },
            "analytical_zero_spike_shortcut": {
                "steps": analytical_steps,
                "reason": "After the observed zero-input rest check, zero Poisson rates remain identically zero; no further Brian integration was needed to know no ORN spikes occur.",
                "no_state_clipping_or_geometry_injection": True,
            },
            "geometry": {
                "banana_centerline_points": [point.tolist() for point in banana_points],
                "banana_capsule_radius_m": BANANA_RADIUS_M,
                "fly_sphere_radius_m": float(g.FLY_R),
                "gap_definition": "minimum point-to-actual banana capsule centerline-segment distance minus banana radius and Fly sphere radius",
                "contacts_injected": False,
            },
            "validity": {
                "trial_complete": bool(complete),
                "denominator_eligible": bool(complete),
                "denominator_n": 1 if complete else 0,
                "status": "complete_blank_control" if complete else "invalid_early_termination",
                "ended_early": bool(fly.ended),
                "termination_time_s": None if complete else actual_duration,
                "termination_position_xyz_m": None if complete else samples[-1]["position_xyz_m"],
            },
        },
        "result": {
            "starting_measured_surface_gap_m": float(starting_gap),
            "minimum_measured_surface_gap_m": float(min_sample["surface_gap_m"]),
            "minimum_gap_time_s": float(min_sample["time_s"]),
            "minimum_gap_position_xyz_m": min_sample["position_xyz_m"],
            "final_position_xyz_m": samples[-1]["position_xyz_m"],
            "surface_gap_samples_recorded": len(samples),
            "surface_gap_sample_dt_s": SAMPLE_DT_S,
        },
    }


if __name__ == "__main__":
    result = run()
    output = ROOT / "reports" / "banana-upwind-no-odor.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "validity": result["metadata"]["validity"], "result": {k: v for k, v in result["result"].items() if k != "samples"}}, indent=2))
