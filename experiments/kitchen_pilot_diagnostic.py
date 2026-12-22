"""Deterministic audit of the saved kitchen pilot inputs and frozen decoder.

Reads only the flight runner's documented schema. It never initializes a brain
or reruns a flight. Missing trials are reported explicitly rather than guessed.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from kitchen_pilot import DT_S, DURATION_S, FROZEN_TYPES, GAP_DT_S, OUT, SEED
from kitchen_pilot.scene import (
    BANANA_RADIUS_M, FLY_RADIUS_M, banana_surfaces, carousel_centers, gaps_at, start_pose,
)
from kitchen_pilot.scene import build_model
from radial_range import sample_sensor_pair
from virtual_gas import encode_sensor_pair
from antenna_steering import AntennaSteering

REPORT = OUT / "diagnostic.json"


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _direction(left: float, right: float) -> float:
    return (left - right) / (left + right) if left + right > 0 else 0.0


def _kinematic_control(sources: np.ndarray, all_sources: bool) -> dict:
    """Noise-free AntennaSteering point-mass control, explicitly not Flybody."""
    xyz, yaw = start_pose()
    decoder = AntennaSteering()
    path = [xyz.copy()]
    commands = []
    gaps = [np.asarray(gaps_at(xyz), dtype=float)]
    steps = int(round(DURATION_S / DT_S))
    for _ in range(steps):
        pairs = np.asarray([sample_sensor_pair(xyz, yaw, source) for source in sources])
        raw = pairs.mean(axis=0) if all_sources else pairs[0]
        rates = encode_sensor_pair(*raw)
        command = float(decoder.step([rates[0]], [rates[1]], 1.0, DT_S))
        yaw += command * DT_S
        xyz = xyz + np.asarray([math.cos(yaw), math.sin(yaw), 0.0]) * 0.14 * DT_S
        commands.append(command)
        path.append(xyz.copy())
        gaps.append(np.asarray(gaps_at(xyz), dtype=float))
    min_gaps = np.min(np.stack(gaps), axis=0)
    return {
        "noise_free": True,
        "not_brain_or_flybody": True,
        "steps": steps,
        "final_xyz_m": xyz.tolist(),
        "final_yaw_rad": yaw,
        "final_bearing_error_to_source_1_rad": _wrap(
            math.atan2(sources[0, 1] - xyz[1], sources[0, 0] - xyz[0]) - yaw
        ),
        "minimum_signed_banana_gaps_m": min_gaps.tolist(),
        "closest_signed_banana_gap_m": float(np.min(min_gaps)),
        "solid_banana_crossing": bool(np.min(min_gaps) <= 0),
        "command_first_rad_s": commands[0],
        "command_mean_rad_s": float(np.mean(commands)),
        "command_min_rad_s": float(np.min(commands)),
        "command_max_rad_s": float(np.max(commands)),
    }


def _nonbanana_collider_sweep(path_xyz: np.ndarray, path_times: np.ndarray | None = None) -> dict:
    """Use MuJoCo geom-distance queries along a sampled point trajectory.

    The scene's visible fly body is a 4 mm-radius sphere. Subtracting its excess
    2.5 mm gives distance for the pilot's scored 1.5 mm fly sphere. This checks
    geometric proximity only; the flight runner does not enforce these contacts.
    """
    try:
        import mujoco
    except ImportError:
        return {"available": False, "reason": "MuJoCo unavailable"}
    model = build_model(include_visual_fly=True)
    data = mujoco.MjData(model)
    fly_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "visual_fly_body")
    mocap = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "visual_fly")
    mocap_id = int(model.body_mocapid[mocap])
    if fly_geom < 0 or mocap_id < 0:
        return {"available": False, "reason": "visual fly probe geom unavailable"}
    excluded = {fly_geom}
    # Exclude only the scored banana-body capsules. Stems, crowns, rings, rack,
    # room, table, and furniture remain obstacles in the environmental sweep.
    banana_names = tuple(f"banana_{index}_" for index in range(5))
    obstacles = []
    for index in range(model.ngeom):
        if index in excluded:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index) or f"geom_{index}"
        if name.startswith(banana_names) or name.startswith("visual_fly_"):
            continue
        obstacles.append((index, name))
    per_geom = {name: (math.inf, None) for _index, name in obstacles}
    first_contact = None
    first_contact_by_geom = {name: None for _index, name in obstacles}
    for sample_index, point in enumerate(path_xyz):
        time_s = None if path_times is None else float(path_times[sample_index])
        data.mocap_pos[mocap_id] = point
        mujoco.mj_forward(model, data)
        for index, name in obstacles:
            distance = float(mujoco.mj_geomDistance(model, data, fly_geom, index, 10.0, None))
            # Probe sphere is 2.5 mm larger than FLY_RADIUS_M.
            adjusted = distance + (0.0040 - FLY_RADIUS_M)
            if adjusted < per_geom[name][0]:
                per_geom[name] = (adjusted, point.tolist())
            if adjusted <= 0 and first_contact_by_geom[name] is None:
                first_contact_by_geom[name] = {"time_s": time_s, "xyz_m": point.tolist(),
                                               "signed_clearance_m": adjusted}
                if first_contact is None:
                    first_contact = {"geom": name, "time_s": time_s, "xyz_m": point.tolist(),
                                     "signed_clearance_m": adjusted}
    closest_name, (closest_gap, at) = min(per_geom.items(), key=lambda item: item[1][0])
    return {
        "available": True,
        "sample_count": len(path_xyz),
        "excluded_geom_prefixes": list(banana_names),
        "probe_radius_m": 0.004,
        "adjusted_scored_fly_radius_m": FLY_RADIUS_M,
        "closest_nonbanana_geom": closest_name,
        "closest_adjusted_signed_clearance_m": closest_gap,
        "closest_xyz_m": at,
        "negative_clearance_detected": bool(closest_gap <= 0),
        "earliest_contact": first_contact,
        "earliest_contact_by_geom": first_contact_by_geom,
        "per_geom_min_adjusted_clearance_m": {name: value[0] for name, value in per_geom.items()},
        "limitation": "post-processed geometric sphere-to-geom clearance; these contacts are not enforced by flight.py",
    }


def _geometric_arc_reachability(source: np.ndarray, centers: np.ndarray) -> dict:
    """Oracle-selected constant-curvature arc through one source, not a controller."""
    start, yaw0 = start_pose()
    delta = np.asarray(source, dtype=float) - start
    forward = np.asarray([math.cos(yaw0), math.sin(yaw0), 0.0])
    left = np.asarray([-math.sin(yaw0), math.cos(yaw0), 0.0])
    forward_offset = float(np.dot(delta, forward))
    lateral_offset = float(np.dot(delta, left))
    distance_sq = float(np.dot(delta[:2], delta[:2]))
    yaw_rate = 2.0 * 0.14 * lateral_offset / distance_sq
    limit = 1.5
    if abs(yaw_rate) > limit:
        return {"geometric_oracle_only": True, "feasible_under_yaw_rate_limit": False,
                "required_yaw_rate_rad_s": yaw_rate, "yaw_rate_limit_rad_s": limit}
    turn_angle = 2.0 * math.atan2(lateral_offset, forward_offset)
    target_time = turn_angle / yaw_rate
    points, times = [], []
    min_gaps = np.full(5, math.inf)
    min_times = [None] * 5
    first_entry = None
    time_s = 0.0
    while time_s <= min(target_time + 0.05, DURATION_S) + 1e-12:
        if abs(yaw_rate) < 1e-12:
            point = start + forward * 0.14 * time_s
        else:
            theta = yaw0 + yaw_rate * time_s
            point = start + np.asarray([
                0.14 / yaw_rate * (math.sin(theta) - math.sin(yaw0)),
                -0.14 / yaw_rate * (math.cos(theta) - math.cos(yaw0)),
                0.0,
            ])
        current = np.asarray(gaps_at(point), dtype=float)
        for i, gap in enumerate(current):
            if gap < min_gaps[i]:
                min_gaps[i], min_times[i] = float(gap), float(time_s)
        points.append(point.copy())
        times.append(float(time_s))
        if current[0] <= 0.020:
            first_entry = float(time_s)
            break
        time_s += GAP_DT_S
    furniture = _nonbanana_collider_sweep(np.asarray(points), np.asarray(times))
    return {
        "geometric_oracle_only": True,
        "not_a_controller_or_neural_flight": True,
        "construction": "constant curvature through source 1 using yaw_rate = 2*v*lateral_offset/distance_xy^2",
        "source_1_xyz_m": np.asarray(source).tolist(),
        "forward_offset_m": forward_offset,
        "signed_lateral_offset_m": lateral_offset,
        "required_yaw_rate_rad_s": yaw_rate,
        "yaw_rate_limit_rad_s": limit,
        "within_yaw_rate_limit": bool(abs(yaw_rate) <= limit),
        "theoretical_time_to_source_center_s": target_time,
        "first_2cm_surface_entry_time_s": first_entry,
        "reached_2cm_surface_entry": first_entry is not None,
        "minimum_signed_banana_gaps_m_until_entry_or_bound": min_gaps.tolist(),
        "minimum_gap_times_s": min_times,
        "nonbanana_clearance_until_entry": furniture,
    }


def _trial(condition: str) -> dict | None:
    path = OUT / f"s{SEED}-{condition}.json"
    if not path.is_file():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc["seed"] != SEED or doc["condition"] != condition:
        raise ValueError(f"unexpected seed/condition in {path}")
    if doc["experiment_id"] != "kitchen-pilot-five-hanging-bananas":
        raise ValueError(f"unexpected experiment in {path}")
    return doc


def _reconstruct_record(doc: dict, centers: np.ndarray) -> dict:
    """Independently replay logged sensor inputs and every 2 ms fruit gap."""
    frames = doc["frames"]
    condition = doc["condition"]
    odor_meta = doc["metadata"]["odor"]
    if int(odor_meta["source_count"]) != (5 if condition == "odor" else 0):
        raise ValueError(f"{condition}: odor source count does not match condition")
    expected_sources = centers if condition == "odor" else np.empty((0, 3))
    if not np.allclose(np.asarray(odor_meta["sources_xyz_m"], dtype=float).reshape(-1, 3),
                       expected_sources, rtol=0, atol=1e-12):
        raise ValueError(f"{condition}: recorded source centers differ from scene geometry")
    if abs(float(odor_meta["sensor_scale_m"]) - 0.50) > 1e-15:
        raise ValueError(f"{condition}: unexpected plume scale")
    raw_error = np.zeros(2)
    mean_error = np.zeros(2)
    rate_error = np.zeros(2)
    for index, frame in enumerate(frames):
        if index == 0:
            xyz, yaw = start_pose()
        else:
            xyz = np.asarray(frames[index - 1]["xyz_m"], dtype=float)
            yaw = float(frames[index - 1]["yaw_rad"])
        expected_by_source = (np.zeros((5, 2)) if condition == "blank" else
                              np.asarray([sample_sensor_pair(xyz, yaw, source) for source in centers]))
        expected_mean = expected_by_source.mean(axis=0)
        expected_rates = np.asarray(encode_sensor_pair(*expected_mean))
        raw_error = np.maximum(raw_error, np.max(np.abs(
            expected_by_source - np.asarray(frame["sensor_raw_concentration_by_source_lr"], dtype=float)
        ), axis=0))
        mean_error = np.maximum(mean_error, np.abs(
            expected_mean - np.asarray(frame["sensor_raw_concentration_mean_lr"], dtype=float)
        ))
        rate_error = np.maximum(rate_error, np.abs(
            expected_rates - np.asarray(frame["odor_rates_hz_lr"], dtype=float)
        ))

    trace = doc["scoring_trace"]
    times = np.asarray(trace["t_s"], dtype=float)
    recorded = np.asarray(trace["gap_m"], dtype=float)
    reconstructed = []
    n_frames = len(frames)
    for time_s in times:
        step_nearest = int(round(float(time_s) / DT_S))
        if abs(float(time_s) - step_nearest * DT_S) <= 1e-9 and step_nearest > 0:
            left_index, fraction = step_nearest - 1, 1.0
        else:
            left_index = int(math.floor(float(time_s) / DT_S + 1e-12))
            fraction = (float(time_s) - left_index * DT_S) / DT_S
        if time_s <= 1e-12:
            point = np.asarray(frames[0]["xyz_m"], dtype=float)
        else:
            if left_index + 1 >= n_frames:
                raise ValueError(f"{condition}: scoring sample extends past recorded frames")
            p0 = np.asarray(frames[left_index]["xyz_m"], dtype=float)
            p1 = np.asarray(frames[left_index + 1]["xyz_m"], dtype=float)
            point = p0 + (p1 - p0) * fraction
        reconstructed.append(gaps_at(point))
    reconstructed = np.round(np.asarray(reconstructed, dtype=float), 9)
    recorded = np.round(recorded, 9)
    if reconstructed.shape != recorded.shape:
        raise ValueError(f"{condition}: scoring trace shape mismatch")
    gap_error = np.abs(reconstructed - recorded)
    entries = []
    minima = []
    minimum_times = []
    for banana_index in range(5):
        hit_indices = np.flatnonzero(reconstructed[:, banana_index] <= float(trace["threshold_m"]))
        entries.append(None if len(hit_indices) == 0 else float(times[int(hit_indices[0])]))
        values = reconstructed[:, banana_index]
        min_index = int(np.argmin(values))
        minima.append(float(values[min_index]))
        minimum_times.append(float(times[min_index]))
    return {
        "sensor_and_encoder_reconstruction": {
            "checked_frames": len(frames),
            "per_antenna_max_abs_error": {
                "left": {"raw_per_source_normalized": float(raw_error[0]),
                         "raw_mean_normalized": float(mean_error[0]), "encoded_rate_hz": float(rate_error[0])},
                "right": {"raw_per_source_normalized": float(raw_error[1]),
                          "raw_mean_normalized": float(mean_error[1]), "encoded_rate_hz": float(rate_error[1])},
            },
            "mean_raw_before_single_encoder_call": True,
        },
        "scoring_trace_reconstruction": {
            "checked_2ms_samples": len(times),
            "maximum_abs_gap_error_m_by_banana": np.max(gap_error, axis=0).tolist(),
            "entry_times_s_by_banana": entries,
            "recorded_entry_times_s_by_banana": doc["result"]["entry_time_s"],
            "minimum_signed_gaps_m_by_banana": minima,
            "earliest_minimum_times_s_by_banana": minimum_times,
            "recorded_minimum_signed_gaps_m_by_banana": doc["result"]["minimum_gap_m"],
        },
    }


def _audit_trial(doc: dict, centers: np.ndarray) -> dict:
    frames = doc["frames"]
    if not frames or frames[0]["t_s"] != 0.0:
        raise ValueError("flight frames must begin at t=0")
    initial = frames[0]
    start, yaw0 = start_pose()
    if not np.allclose(initial["xyz_m"], start, rtol=0, atol=1e-10):
        raise ValueError("saved initial position differs from scene.start_pose")
    if abs(initial["yaw_rad"] - yaw0) > 1e-10:
        raise ValueError("saved initial yaw differs from scene.start_pose")

    # Reconstruct exactly flight._odor_rates: five raw pairs, mean first, encode once.
    condition = doc["condition"]
    if tuple(doc["metadata"]["frozen_candidate_order"]) != FROZEN_TYPES:
        raise ValueError(f"{condition}: frozen selected DN types/order changed")
    if doc["metadata"]["decoder"]["class"] != "AntennaSteering":
        raise ValueError(f"{condition}: unexpected decoder")
    if abs(float(doc["metadata"]["decoder"]["tau_s"]) - 0.10) > 1e-15 or \
       abs(float(doc["metadata"]["decoder"]["gain"]) - 3.5) > 1e-15 or \
       abs(float(doc["metadata"]["decoder"]["limit"]) - 1.5) > 1e-15:
        raise ValueError(f"{condition}: frozen decoder parameters differ from AntennaSteering defaults")
    scales = doc["metadata"]["frozen_scales"]
    per_source = np.zeros((5, 2)) if condition == "blank" else np.asarray(
        [sample_sensor_pair(start, yaw0, source) for source in centers], dtype=float
    )
    mean_raw = per_source.mean(axis=0)
    encoded = np.asarray(encode_sensor_pair(*mean_raw), dtype=float)
    recorded_source = np.asarray(initial["sensor_raw_concentration_by_source_lr"], dtype=float)
    recorded_mean = np.asarray(initial["sensor_raw_concentration_mean_lr"], dtype=float)
    recorded_rates = np.asarray(initial["odor_rates_hz_lr"], dtype=float)
    if recorded_source.shape != (5, 2) or not np.allclose(recorded_source, per_source, rtol=0, atol=1e-12):
        raise ValueError(f"{condition}: saved initial per-source inputs do not reconstruct")
    if not np.allclose(recorded_mean, mean_raw, rtol=0, atol=1e-12):
        raise ValueError(f"{condition}: saved mean input does not reconstruct")
    if not np.allclose(recorded_rates, encoded, rtol=0, atol=1e-12):
        raise ValueError(f"{condition}: saved encoder rates do not reconstruct")

    decoder = AntennaSteering()
    max_input_error = 0.0
    max_command_error = 0.0
    first = None
    count = 0
    for frame in frames[1:]:
        if frame["neural_record_status"] != "measured":
            raise ValueError(f"{condition}: non-measured sensory frame")
        pool = np.asarray(frame["pool_LR"], dtype=float)
        if not np.allclose(pool, frame["decoder_input"], rtol=0, atol=0):
            raise ValueError(f"{condition}: decoder input differs from selected DN pool")
        recomputed_pool = np.zeros(2)
        for name in FROZEN_TYPES:
            mean = np.asarray(frame["dn_type_means"][name], dtype=float)
            scaled = np.asarray(frame["dn_type_scaled"][name], dtype=float)
            scale = float(scales[name])
            if not np.allclose(scaled, mean / scale, rtol=0, atol=1e-12):
                raise ValueError(f"{condition}: {name} scaled means do not reconstruct from saved scale")
            recomputed_pool += scaled
        if not np.allclose(pool, recomputed_pool, rtol=0, atol=1e-12):
            raise ValueError(f"{condition}: frozen type pool does not reconstruct")
        command = float(decoder.step([pool[0]], [pool[1]], 1.0, DT_S))
        max_input_error = max(max_input_error, float(np.max(np.abs(pool - np.asarray(frame["decoder_input"], dtype=float)))))
        max_command_error = max(max_command_error, abs(command - float(frame["cmd_yaw_rate_rad_s"])))
        if first is None:
            xyz = start
            nearest_index = int(np.argmin(np.linalg.norm(centers[:, :2] - xyz[:2], axis=1)))
            bearing = math.atan2(centers[nearest_index, 1] - xyz[1], centers[nearest_index, 0] - xyz[0])
            # The stored rates are external odor drive; ORN spikes/DN pool/command
            # are post-step outputs from this tick, after which the fly advances.
            first = {
                "time_s": frame["t_s"],
                "orn_rate_left_hz": frame["orn_rate_left_hz"],
                "orn_rate_right_hz": frame["orn_rate_right_hz"],
                "orn_spike_counts_lr": [sum(frame["orn_spikes_left_per_cell"]), sum(frame["orn_spikes_right_per_cell"])],
                "selected_dn_means_lr": frame["dn_type_means"],
                "selected_dn_scaled_lr": frame["dn_type_scaled"],
                "selected_pool_lr": pool.tolist(),
                "command_yaw_rate_rad_s": frame["cmd_yaw_rate_rad_s"],
                "command_sign": int(np.sign(frame["cmd_yaw_rate_rad_s"])),
                "nearest_source_index_zero_based": nearest_index,
                "nearest_source_bearing_rad": bearing,
                "pre_step_yaw_rad": float(frames[0]["yaw_rad"]),
                "nearest_source_bearing_error_rad": _wrap(bearing - float(frames[0]["yaw_rad"])),
                "command_direction_vs_target": "positive yaw is counter-clockwise; target left means positive yaw",
            }
        count += 1
    expected = int(round(float(doc["metadata"]["duration_limit_s"]) / DT_S))
    if count != len(frames) - 1:
        raise ValueError("inconsistent measured-step count")
    complete_6s = (doc["status"] == "duration_reached" and
                   abs(float(doc["result"]["duration_s"]) - DURATION_S) <= 1e-9 and
                   len(frames) == expected + 1)
    solid = doc["result"]["solid_crossing"]
    valid_solid = doc["status"] == "solid_crossing" and solid is not None and float(solid["gap_m"]) <= 0
    post_solid_frames = []
    if solid is not None:
        event_time = float(solid["time_s"])
        post_solid_frames = [float(frame["t_s"]) for frame in frames
                             if float(frame["t_s"]) > event_time + DT_S + 1e-9]
    return {
        "status": doc["status"], "duration_s": doc["result"]["duration_s"],
        "frames": len(frames), "complete_6s_or_valid_solid_crossing": bool(complete_6s or valid_solid),
        "valid_solid_crossing": bool(valid_solid),
        "post_solid_data_detected": bool(post_solid_frames),
        "post_solid_data_invalid": bool(post_solid_frames),
        "initial_five_source_raw_lr": per_source.tolist(),
        "initial_five_source_mean_lr": mean_raw.tolist(),
        "initial_encoded_odor_rates_hz_lr": encoded.tolist(),
        "initial_encoded_left_minus_right_hz": float(encoded[0] - encoded[1]),
        "initial_per_source_normalized_lr_asymmetry": [
            _direction(*pair) for pair in per_source
        ],
        "initial_multisource_normalized_mean_asymmetry": _direction(*mean_raw),
        "first_neural_step": first,
        "frozen_decoder_replay": {
            "replayed_every_step": True,
            "max_command_abs_error_rad_s": max_command_error,
            "pool_is_exact_decoder_input": True,
            "steps": count,
        },
        "independent_reconstruction": _reconstruct_record(doc, centers),
    }


def main() -> dict:
    centers = carousel_centers()
    surfaces = banana_surfaces()
    start, yaw = start_pose()
    gaps = np.asarray(gaps_at(start), dtype=float)
    closest = int(np.argmin(gaps))
    # Straight, constant-speed, 6 s trajectory from initial heading, ignoring
    # body dynamics. Exact segment-to-segment closest distances to the proxies.
    end = start + np.array([math.cos(yaw), math.sin(yaw), 0.0]) * 0.14 * DURATION_S
    segment = end - start
    straight_gaps = []
    for surface in surfaces:
        distances = []
        for a, b in zip(surface[:-1], surface[1:]):
            # Segment-to-segment distance in 3D, including endpoints. The pilot
            # polyline segments are capsules with the recorded banana radius.
            u, v = segment, b - a
            w = start - a
            aa, bb, cc = float(np.dot(u, u)), float(np.dot(u, v)), float(np.dot(v, v))
            dd, ee = float(np.dot(u, w)), float(np.dot(v, w))
            denominator = aa * cc - bb * bb
            s = 0.0 if denominator <= 1e-18 else float(np.clip((bb * ee - cc * dd) / denominator, 0.0, 1.0))
            t = float(np.clip((bb * s + ee) / cc, 0.0, 1.0))
            s = float(np.clip((bb * t - dd) / aa, 0.0, 1.0))
            distances.append(float(np.linalg.norm((start + s * u) - (a + t * v))))
        straight_gaps.append(min(distances) - BANANA_RADIUS_M - FLY_RADIUS_M)

    # Identical deterministic blank definition: zero raw concentrations and
    # a single call to the existing normalized-source encoder.
    blank_raw = np.zeros(2)
    blank_rates = encode_sensor_pair(*blank_raw)
    sources_raw = np.asarray([sample_sensor_pair(start, yaw, source) for source in centers])
    mean_raw = sources_raw.mean(axis=0)
    rates = encode_sensor_pair(*mean_raw)
    # Isolate sensor sign/kinematic reachability with documented decoder.
    control = AntennaSteering()
    control_commands = []
    for _ in range(int(round(DURATION_S / DT_S))):
        control_commands.append(control.step([rates[0]], [rates[1]], 1.0, DT_S))

    odor, blank = _trial("odor"), _trial("blank")
    trials = {"odor": None if odor is None else _audit_trial(odor, centers),
              "blank": None if blank is None else _audit_trial(blank, centers)}
    initialized_match = None
    if odor and blank:
        initialized_match = bool(
            odor["seed"] == blank["seed"] == SEED and
            np.allclose(odor["frames"][0]["xyz_m"], blank["frames"][0]["xyz_m"], rtol=0, atol=1e-10) and
            abs(odor["frames"][0]["yaw_rad"] - blank["frames"][0]["yaw_rad"]) <= 1e-10 and
            np.array_equal(np.asarray(odor["frames"][0]["fly_qpos"]),
                           np.asarray(blank["frames"][0]["fly_qpos"])) and
            odor["metadata"]["frozen_manifest_sha256"] == blank["metadata"]["frozen_manifest_sha256"]
        )
    single_rates = np.asarray(encode_sensor_pair(*sources_raw[0]), dtype=float)
    nearest_bearing = math.atan2(centers[0, 1] - start[1], centers[0, 0] - start[0])
    result = {
        "audit_id": "kitchen-pilot-deterministic-input-and-decoder-audit",
        "scope": "No brain initialization or flight rerun; exact scene, sensor, encoder, and saved-record reconstruction.",
        "geometry": {
            "seed": SEED, "start_xyz_m": start.tolist(), "initial_yaw_rad": yaw,
            "banana_centers_xyz_m": centers.tolist(), "banana_count": len(surfaces),
            "banana_radius_m": BANANA_RADIUS_M, "fly_radius_m": FLY_RADIUS_M,
            "surface_clearance_formula": "centerline distance - 0.0085 m banana radius - 0.0015 m fly radius",
            "initial_signed_gaps_m": gaps.tolist(), "nearest_initial_banana_zero_based": closest,
            "nearest_initial_surface_gap_m": float(gaps[closest]),
            "straight_6s_endpoint_xyz_m": end.tolist(), "straight_6s_signed_gaps_by_banana_m": straight_gaps,
            "straight_6s_closest_signed_gap_m": min(straight_gaps),
            "straight_6s_reaches_solid_surface": bool(min(straight_gaps) <= 0),
            "straight_6s_time_lower_bound_to_nearest_initial_surface_s": float(max(0.0, gaps[closest]) / 0.14),
            "straight_6s_time_lower_bound_to_2cm_entry_s": float(max(0.0, gaps[closest] - 0.020) / 0.14),
            "nearest_source_bearing_rad": nearest_bearing,
            "nearest_source_bearing_error_from_heading_rad": _wrap(nearest_bearing - yaw),
            "maximum_yaw_rate_rad_s": 1.5,
            "minimum_time_to_rotate_to_nearest_bearing_s": abs(_wrap(nearest_bearing - yaw)) / 1.5,
            "oracle_constant_curvature_reachability": _geometric_arc_reachability(centers[0], centers),
            "nearest_source_reference_only_not_feedback": True,
        },
        "input_reconstruction": {
            "source_count": 5, "raw_concentrations_normalized_dimensionless": True,
            "aggregate_rule": "mean the five raw left antenna concentrations and mean the five raw right concentrations; call encode_sensor_pair once",
            "initial_per_source_raw_lr": sources_raw.tolist(), "initial_mean_raw_lr": mean_raw.tolist(),
            "initial_normalized_asymmetry_mean_field": _direction(*mean_raw),
            "initial_encoder_rates_hz_lr": list(rates),
            "initial_encoder_left_minus_right_hz": float(rates[0] - rates[1]),
            "nearest_source_single_encoder_rates_hz_lr": single_rates.tolist(),
            "nearest_source_single_encoder_left_minus_right_hz": float(single_rates[0] - single_rates[1]),
            "nearest_source_single_normalized_lr_asymmetry": _direction(*sources_raw[0]),
            "all_five_normalized_lr_asymmetry": _direction(*mean_raw),
            "blank_raw_lr": blank_raw.tolist(), "blank_encoder_rates_hz_lr": list(blank_rates),
            "five_source_cancellation": bool(abs(_direction(*mean_raw)) < 1e-6 and any(abs(_direction(*p)) > 1e-4 for p in sources_raw)),
            "initial_per_source_normalized_lr_asymmetry": [_direction(*pair) for pair in sources_raw],
        },
        "sensor_only_antenna_steering_positive_control": {
            "not_brain_or_flybody": True, "noise_free": True,
            "decoder": {"tau_s": 0.10, "gain": 3.5, "limit_rad_s": 1.5, "dt_s": DT_S},
            "first_command_rad_s": control_commands[0], "mean_command_6s_rad_s": float(np.mean(control_commands)),
            "maximum_absolute_command_rad_s": float(max(abs(v) for v in control_commands)),
            "interpretation": "sensor-to-heading-sign/kinematic control only; not evidence about the frozen connectome",
            "single_nearest_source": _kinematic_control(centers[:1], all_sources=False),
            "all_five_sources_mean_then_encode": _kinematic_control(centers, all_sources=True),
        },
        "straight_flight_nonbanana_collider_clearance": _nonbanana_collider_sweep(
            np.linspace(start, end, int(round(DURATION_S / 0.002)) + 1)
        ),
        "saved_trials": {"odor": trials["odor"], "blank": trials["blank"],
                         "same_seed_initialization_and_frozen_manifest": initialized_match},
        "saved_trial_nonbanana_collider_sweeps": {},
        "causal_limits": [
            "The nearest source bearing is a geometric reference, not an oracle target or feedback supplied to the fly.",
            "Antenna inputs are synthetic static radial fields; the five-source aggregate can cancel lateral contrast.",
            "Saved ORN, selected DN, and command records are readouts; their correlation with a target bearing does not establish biological causation.",
            "The positive control uses AntennaSteering directly and does not test the frozen DN pathway or Flybody response.",
        ],
    }
    for condition, doc in (("odor", odor), ("blank", blank)):
        if doc is None:
            result["saved_trial_nonbanana_collider_sweeps"][condition] = None
            continue
        frames = doc["frames"]
        solid = doc["result"]["solid_crossing"]
        if solid is not None:
            # Once the scoring trace reports solid contact, later body frames
            # are not valid evidence for a nonbanana intersection sweep.
            cutoff = float(solid["time_s"])
            frames = [frame for frame in frames if float(frame["t_s"]) <= cutoff + 1e-9]
        result["saved_trial_nonbanana_collider_sweeps"][condition] = _nonbanana_collider_sweep(
            np.asarray([frame["xyz_m"] for frame in frames], dtype=float),
            np.asarray([frame["t_s"] for frame in frames], dtype=float),
        )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
