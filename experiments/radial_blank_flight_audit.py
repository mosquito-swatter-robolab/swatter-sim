"""Independent audit of the three seed-211 radial blank-flight records."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
for item in (ROOT, EXP):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

OUT = ROOT / "reports" / "radial-blank" / "flight"
MANIFEST = ROOT / "reports" / "radial-blank" / "screen" / "frozen-selection.json"
CONDITIONS = ("left", "right", "blank")
SEED = 211


def _sha_json(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _surface_gap(point: np.ndarray, vertices: np.ndarray) -> float:
    from banana_choice_gap import signed_surface_gap
    return float(signed_surface_gap(point, vertices))


def _load_manifest() -> dict[str, Any]:
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"missing frozen screen manifest: {MANIFEST}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("status") != "frozen":
        raise ValueError(f"screen manifest is not frozen: {manifest.get('status')}")
    if manifest.get("manifest_sha256") != _sha_json(
            {k: v for k, v in manifest.items() if k != "manifest_sha256"}):
        raise ValueError("screen manifest SHA-256 mismatch")
    selected = manifest.get("selected_types")
    ids = manifest.get("selected_ids")
    if not isinstance(selected, list) or not 1 <= len(selected) <= 2 or not isinstance(ids, dict):
        raise ValueError("manifest must contain one or two selected DN types and IDs")
    for name in selected:
        if name not in ids or not ids[name].get("left") or not ids[name].get("right"):
            raise ValueError(f"manifest has incomplete bilateral IDs for {name}")
    return manifest


def _audit_trial(condition: str, manifest: dict[str, Any]) -> dict[str, Any]:
    import radial_range
    import virtual_gas
    from antenna_steering import AntennaSteering

    path = OUT / f"s{SEED}-{condition}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    issues: list[str] = []
    require = lambda ok, message: issues.append(message) if not ok else None
    require(doc.get("experiment_id") == "radial-blank-frozen-dn-flight", "wrong experiment_id")
    require(doc.get("seed") == SEED and doc.get("condition") == condition, "seed/condition mismatch")
    require(doc.get("status") == "duration_reached", f"status is {doc.get('status')!r}")
    meta = doc.get("metadata", {})
    result = doc.get("result", {})
    frames = doc.get("frames", [])
    require(meta.get("robot") == "off", "robot was not marked off")
    require(meta.get("forced_dn_spikes") is False, "forced DN spikes not explicitly false")
    require(meta.get("frozen_manifest_sha256") == manifest.get("manifest_sha256"), "trial frozen manifest hash differs")
    require(meta.get("frozen_candidate_order") == manifest.get("selected_types"), "selected DN type order differs")
    require(meta.get("frozen_candidate_ids") == manifest.get("selected_ids"), "selected DN IDs differ")
    scales = manifest.get("scales", {name: 1.0 for name in manifest["selected_types"]})
    require(meta.get("frozen_scales", scales) == scales, "recorded DN scales differ from manifest")
    require(abs(float(meta.get("dt_s", -1)) - 0.01) < 1e-12, "time step is not 10 ms")
    require(abs(float(meta.get("duration_limit_s", -1)) - 5.0) < 1e-12, "duration is not 5 s")
    require(abs(float(meta.get("interpolation_dt_s", -1)) - 0.002) < 1e-12, "gap interpolation is not 2 ms")
    require(len(frames) == 501 and result.get("recorded_frames") == 501
            and result.get("expected_frames") == 501, f"expected 501 frames, found {len(frames)}")
    if condition == "blank":
        require(meta.get("source_xyz_m") is None and meta.get("source_offset_m") is None,
                "blank has a fabricated source position")
        require("odorless" in str(meta.get("blank_definition", "")), "blank target/source definition unclear")
    else:
        require(meta.get("source_xyz_m") is not None, "odor condition lacks a source")

    expected_surfaces = meta.get("banana_surface_xyz_m", {})
    require(set(expected_surfaces) == {"left", "right"}, "missing left/right scoring surfaces")
    surfaces = {side: np.asarray(points, dtype=float) for side, points in expected_surfaces.items()}
    require(bool(frames), "missing frames")
    if not frames:
        return {"condition": condition, "path": str(path), "issues": issues or ["no frames"]}

    decoder = AntennaSteering(tau=float(meta.get("decoder", {}).get("tau_s", 0.10)),
                              gain=float(meta.get("decoder", {}).get("gain", 3.5)),
                              limit=float(meta.get("decoder", {}).get("limit", 1.5)))
    command_errors: list[float] = []
    sensor_errors: list[float] = []
    pool_errors: list[float] = []
    for frame_index, frame in enumerate(frames):
        t = float(frame.get("t_s", -999))
        require(abs(t - frame_index * 0.01) < 1e-8, f"frame {frame_index}: wrong timestamp")
        names = list(manifest["selected_types"])
        means = frame.get("dn_type_means", {})
        require(set(means) == set(names), f"frame {frame_index}: DN type means don't match manifest")
        scales_per_type = meta.get("frozen_scales", scales)
        pooled = [sum(float(means[name][side_i]) / float(scales_per_type[name]) for name in names)
                  for side_i in range(2)]
        recorded_pool = np.asarray(frame.get("pool_LR", [math.nan, math.nan]), dtype=float)
        pool_errors.append(float(np.max(np.abs(recorded_pool - pooled))))
        if frame_index == 0:
            expected_cmd = 0.0
        else:
            expected_cmd = float(decoder.step([pooled[0]], [pooled[1]], 1.0, 0.01))
        command_errors.append(abs(float(frame.get("cmd_yaw_rate_rad_s", math.nan)) - expected_cmd))
        require(frame.get("forced_dn_spikes", False) is False,
                f"frame {frame_index}: frame records forced DN activity")
        require("dn_spike_override" not in frame and "forced_dn_spike_ids" not in frame,
                f"frame {frame_index}: intervention fields present")

        # Each frame's sensor/rates/spikes were produced before Flybody advanced
        # from frame i-1 to the pose stored in frame i. Frame zero is the initial pose.
        sensor_frame = frames[max(0, frame_index - 1)]
        sensor_pose = np.asarray(sensor_frame.get("xyz_m", []), dtype=float)
        sensor_yaw = float(sensor_frame.get("yaw_rad", math.nan))
        if len(sensor_pose) == 3 and condition != "blank":
            source = np.asarray(meta["source_xyz_m"], dtype=float)
            expected_sensors = radial_range.sample_sensor_pair(sensor_pose, sensor_yaw, source)
        else:
            expected_sensors = (0.0, 0.0)
        recorded_sensor = np.asarray(frame.get("sensor_raw_normalized_lr", [math.nan, math.nan]), dtype=float)
        sensor_errors.append(float(np.max(np.abs(recorded_sensor - expected_sensors))))
        require(np.allclose(frame.get("sensor_used_normalized_lr", []), expected_sensors, rtol=0, atol=1e-12),
                f"frame {frame_index}: used sensor differs from expected")
        expected_rates = virtual_gas.encode_sensor_pair(*expected_sensors)
        require(np.allclose(frame.get("rates_applied_hz_lr", []), expected_rates, rtol=0, atol=1e-9),
                f"frame {frame_index}: ORN encoder rates differ")
    require(max(command_errors, default=0.0) <= 1e-9, "decoder commands do not reconstruct")
    require(max(pool_errors, default=0.0) <= 1e-12, "recorded pool does not equal selected DN means")
    require(max(sensor_errors, default=0.0) <= 1e-10, "recorded sensor doesn't match radial sampler / blank zero")

    minima = {side: {"minimum_gap_m": math.inf, "time_s": None} for side in ("left", "right")}
    initial_xyz = np.asarray(frames[0]["xyz_m"], dtype=float)
    entries: dict[str, float | None] = {side: None for side in ("left", "right")}
    for side in ("left", "right"):
        gap0 = _surface_gap(initial_xyz, surfaces[side])
        minima[side] = {"minimum_gap_m": gap0, "time_s": 0.0}
        if gap0 <= float(meta.get("threshold_m", 0.02)):
            entries[side] = 0.0
    for i in range(len(frames) - 1):
        p0 = np.asarray(frames[i]["xyz_m"], dtype=float)
        p1 = np.asarray(frames[i + 1]["xyz_m"], dtype=float)
        for sub in range(1, 6):
            frac = sub / 5.0
            pose = p0 + (p1 - p0) * frac
            t = i * 0.01 + frac * 0.01
            for side in ("left", "right"):
                gap = _surface_gap(pose, surfaces[side])
                if gap < minima[side]["minimum_gap_m"]:
                    minima[side] = {"minimum_gap_m": gap, "time_s": t}
                if entries[side] is None and gap <= float(meta.get("threshold_m", 0.02)):
                    entries[side] = t
    first_side = min((side for side, time in entries.items() if time is not None),
                     key=lambda side: entries[side]) if any(v is not None for v in entries.values()) else None
    first_time = None if first_side is None else entries[first_side]
    if condition == "blank":
        outcome = "blank_no_entry" if first_time is None else "blank_scoring_surface_entry"
    elif first_time is None:
        outcome = "no_entry"
    else:
        outcome = "target_first" if first_side == condition else "other_fruit_first"
    require(result.get("entry_time_s_by_side") == entries, "reported first-entry side times differ from 2 ms reconstruction")
    require(result.get("first_entry_side") == first_side, "reported first-entry side differs")
    require(result.get("entry_time_s") == first_time, "reported first-entry time differs")
    require(result.get("outcome") == outcome, f"reported outcome differs; reconstructed {outcome}")
    for side in ("left", "right"):
        reported = result.get("minimum_gap_m", {}).get(side)
        require(reported is not None and abs(float(reported) - minima[side]["minimum_gap_m"]) < 1e-9,
                f"reported {side} minimum surface gap differs")

    samples = {}
    times = [float(frame["t_s"]) for frame in frames]
    for target in (1, 2, 3, 4, 5):
        ix = min(range(len(times)), key=lambda i: abs(times[i] - target))
        f = frames[ix]
        samples[str(target)] = {"frame_time_s": times[ix], "xyz_m": f["xyz_m"], "yaw_rad": f["yaw_rad"]}
    return {
        "condition": condition, "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "status": doc.get("status"), "frame_count": len(frames),
        "manifest_sha256": meta.get("frozen_manifest_sha256"),
        "max_decoder_command_abs_error_rad_s": max(command_errors, default=0.0),
        "max_pool_abs_error": max(pool_errors, default=0.0),
        "max_sensor_abs_error": max(sensor_errors, default=0.0),
        "reconstructed_entry_time_s_by_side": entries,
        "first_entry_side": first_side, "first_entry_time_s": first_time,
        "outcome": outcome, "surface_minima": minima,
        "yaw_and_position_by_second": samples, "issues": issues,
        "passed": not issues,
    }


def audit() -> dict[str, Any]:
    manifest = _load_manifest()
    trials = [_audit_trial(condition, manifest) for condition in CONDITIONS]
    document = {
        "schema_version": 1, "audit_id": "radial-blank-flight-independent-audit",
        "seed": SEED, "manifest_sha256": manifest["manifest_sha256"],
        "checks": ["frozen manifest hash", "no forced DN intervention", "geometry and sensor parity",
                   "501 recorded 10 ms frames", "per-frame DN pool and decoder reconstruction",
                   "2 ms interpolated entry/minimum surface gaps", "1-5 s pose/yaw samples"],
        "trials": trials, "passed": all(t.get("passed", False) for t in trials),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "audit.json"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(target)
    return document


def main() -> int:
    result = audit()
    print(json.dumps({"audit": str(OUT / "audit.json"), "passed": result["passed"],
                      "conditions": {trial["condition"]: {"passed": trial["passed"], "issues": trial["issues"]}
                                     for trial in result["trials"]}}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
