from __future__ import annotations

import csv
import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import laterality_analysis

FRAME_DT = 0.01
EXPECTED_FRAMES = 201
SEED_FOR_PAIR = 31
FILE_RE = re.compile(r"^dp1m-(intact|cut)-s(\d+)-(left|right)\.json$")
CSV_FIELDS = [
    "t", "mode", "seed", "side", "DN_L", "DN_R", "DP_L", "DP_R",
    "x", "y", "z", "yaw", "cmd",
]


def _recomputed_fruit_gap(frames: list[dict], side: str) -> dict:
    arrays = np.asarray([frame["xyz"] for frame in frames], dtype=float)
    recomputed = laterality_analysis._gap_metrics(arrays, side)
    return {
        "entry_threshold_m": recomputed["entry_threshold_m"],
        "first_entry_s": recomputed["first_entry_s"],
        "minimum_surface_gap_m": recomputed["minimum_surface_gap_m"],
        "first_entry_side": recomputed["first_entry_side"],
        "result": _computed_result(recomputed, side),
    }


def repair_derived_gaps() -> dict:
    """Atomically repair only fruit_gap metrics, retaining each raw frame unchanged."""
    audit_entries = []
    cause = (
        "The prior trial driver left its interpolation anchor at the initial pose while advancing the current pose. "
        "Its per-step gap loop therefore sampled initial-to-current chords instead of consecutive 10 ms frame segments. "
        "The raw frames are intact; entries and minima below are recomputed from consecutive frame xyz at 2 ms."
    )
    for path in sorted(REPORTS.glob("dp1m-*.json")):
        match = FILE_RE.match(path.name)
        if match is None:
            continue
        _mode, _seed, side = match.groups()
        doc = json.loads(path.read_text(encoding="utf-8"))
        frames = doc.get("frames")
        if not isinstance(frames, list) or len(frames) != EXPECTED_FRAMES:
            audit_entries.append({"file": path.name, "repaired": False, "reason": "expected exactly 201 frames"})
            continue
        before = doc.get("fruit_gap")
        frames_hash_before = hashlib.sha256(json.dumps(frames, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        after = _recomputed_fruit_gap(frames, side)
        doc["fruit_gap"] = after
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(doc, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)
        saved = json.loads(path.read_text(encoding="utf-8"))
        frames_hash_after = hashlib.sha256(json.dumps(saved["frames"], separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        audit_entries.append({
            "file": path.name, "repaired": True, "raw_frames_unchanged": frames_hash_before == frames_hash_after,
            "raw_frames_sha256_before": frames_hash_before, "raw_frames_sha256_after": frames_hash_after,
            "before": before, "after": after,
        })
    audit = {
        "operation": "recomputed only derived fruit_gap fields in eligible dp1m trial JSON; frame arrays preserved",
        "cause": cause,
        "geometry_and_sampling": "laterality_analysis._gap_metrics: rounded banana_guard._banana_pts geometry shifted Y=-0.10/+0.10 m; 2 cm threshold; consecutive xyz samples interpolated every 2 ms",
        "files": audit_entries,
    }
    path = REPORTS / "dp1m-gap-audit.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)
    return audit


def _close(a, b, tol=1e-8) -> bool:
    return a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol)


def _frame_arrays(frames: list[dict]) -> dict[str, np.ndarray]:
    keys = ("t", "xyz", "yaw", "cmd", "counts", "dp", "orn", "rates", "qpos")
    return {key: np.asarray([frame[key] for frame in frames], dtype=float) for key in keys}


def _computed_result(gaps: dict, side: str) -> str:
    first = gaps["first_entry_s"]
    left, right = first["left"], first["right"]
    if left is None and right is None:
        return "no_entry"
    if left is not None and right is not None and _close(left, right, 1e-12):
        return "tie"
    winner = "left" if right is None or (left is not None and left < right) else "right"
    return "correct_side_first" if winner == side else "other_side_first"


def _compare_gaps(reported: dict, computed: dict, side: str) -> dict:
    issues = []
    if not isinstance(reported, dict):
        return {"matches": False, "issues": ["fruit_gap object missing"]}
    if not _close(reported.get("entry_threshold_m"), 0.020, 1e-12):
        issues.append("entry threshold mismatch")
    for metric in ("first_entry_s", "minimum_surface_gap_m"):
        actual = reported.get(metric)
        expected = computed[metric]
        if not isinstance(actual, dict):
            issues.append(f"{metric} missing")
            continue
        for fruit_side in ("left", "right"):
            av, ev = actual.get(fruit_side), expected[fruit_side]
            if ev is None:
                if av is not None:
                    issues.append(f"{metric}.{fruit_side} expected null, got {av}")
            elif not _close(av, ev, 1e-8):
                issues.append(f"{metric}.{fruit_side} differs: reported={av}, recomputed={ev}")
    expected_result = _computed_result(computed, side)
    if reported.get("result") != expected_result:
        issues.append(f"result differs: reported={reported.get('result')}, recomputed={expected_result}")
    if reported.get("first_entry_side") != computed.get("first_entry_side"):
        issues.append("first_entry_side differs")
    return {"matches": not issues, "issues": issues, "recomputed": computed}


def _trial_metrics(doc: dict, arrays: dict[str, np.ndarray]) -> dict:
    frames = doc["frames"]
    t = arrays["t"]
    valid_times = bool(
        len(t) == EXPECTED_FRAMES
        and _close(t[0], 0.0)
        and _close(t[-1], 2.0)
        and np.allclose(np.diff(t), FRAME_DT, rtol=0.0, atol=1e-8)
    )
    xyz = arrays["xyz"]
    yaw = arrays["yaw"]
    yaw_unwrapped = np.unwrap(yaw)
    yaw_change_deg = float(np.rad2deg(yaw_unwrapped[-1] - yaw_unwrapped[0]))
    integrated_cmd_deg = float(np.rad2deg(np.sum(arrays["cmd"][1:] * np.diff(t))))
    lateral_axis = np.array([-math.sin(yaw[0]), math.cos(yaw[0]), 0.0])
    lateral_displacement = float(np.dot(xyz[-1] - xyz[0], lateral_axis))
    measured = {}
    for name, series in (("DN", arrays["counts"]), ("DP", arrays["dp"])):
        total = series[1:].sum(axis=0)
        early = series[(t > 0.0) & (t <= 0.25)].sum(axis=0)
        denom = float(total.sum())
        early_denom = float(early.sum())
        measured[name] = {
            "total_spikes_LR": [int(v) for v in total],
            "total_lateral_bias_L_minus_R": int(total[0] - total[1]),
            "total_normalized_lateral_bias": float((total[0] - total[1]) / denom) if denom else None,
            "first_250ms_spikes_LR": [int(v) for v in early],
            "first_250ms_lateral_bias_L_minus_R": int(early[0] - early[1]),
            "first_250ms_normalized_lateral_bias": float((early[0] - early[1]) / early_denom) if early_denom else None,
        }
    turn_index = np.flatnonzero(np.abs(yaw_unwrapped - yaw_unwrapped[0]) >= math.radians(1.0))
    cmd_index = np.flatnonzero(np.abs(arrays["cmd"]) > 1e-12)
    return {
        "frame_count": len(frames),
        "duration_s": float(t[-1] - t[0]),
        "timestamps_10ms": valid_times,
        "ended_false": doc.get("ended") is False,
        "integrated_cmd_deg": integrated_cmd_deg,
        "actual_unwrapped_yaw_change_deg": yaw_change_deg,
        "integrated_cmd_minus_yaw_deg": float(integrated_cmd_deg - yaw_change_deg),
        "signed_lateral_displacement_m": lateral_displacement,
        "turn_latency_s": {
            "first_nonzero_command": float(t[cmd_index[0]]) if cmd_index.size else None,
            "first_actual_yaw_change_over_1deg": float(t[turn_index[0]]) if turn_index.size else None,
            "actual_turn_threshold_deg": 1.0,
        },
        "spikes": measured,
    }


def _inspect(path: Path, warnings: list[str]) -> tuple[dict, list[dict]] | None:
    match = FILE_RE.match(path.name)
    if match is None:
        warnings.append(f"ignored unexpected filename: {path.name}")
        return None
    expected_mode, seed_text, expected_side = match.groups()
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        warnings.append(f"{path.name}: JSON read failed: {type(exc).__name__}: {exc}")
        return None
    seed = int(seed_text)
    if doc.get("seed") != seed or doc.get("side") != expected_side or doc.get("mode") != expected_mode:
        warnings.append(f"{path.name}: metadata does not match filename")
    frames = doc.get("frames")
    if not isinstance(frames, list) or len(frames) != EXPECTED_FRAMES:
        warnings.append(f"{path.name}: expected {EXPECTED_FRAMES} frames, got {len(frames) if isinstance(frames, list) else 'missing'}")
        return None
    try:
        arrays = _frame_arrays(frames)
    except (KeyError, TypeError, ValueError) as exc:
        warnings.append(f"{path.name}: frame schema invalid: {exc}")
        return None
    expected_shapes = {
        "t": (EXPECTED_FRAMES,), "xyz": (EXPECTED_FRAMES, 3), "yaw": (EXPECTED_FRAMES,),
        "cmd": (EXPECTED_FRAMES,), "counts": (EXPECTED_FRAMES, 2), "dp": (EXPECTED_FRAMES, 2),
        "orn": (EXPECTED_FRAMES, 2), "rates": (EXPECTED_FRAMES, 2),
    }
    shape_issues = [f"{key} shape {arrays[key].shape}, expected {shape}" for key, shape in expected_shapes.items() if arrays[key].shape != shape]
    if shape_issues:
        warnings.extend(f"{path.name}: {issue}" for issue in shape_issues)
        return None
    if not all(np.isfinite(values).all() for values in arrays.values()):
        warnings.append(f"{path.name}: non-finite frame value")
    metrics = _trial_metrics(doc, arrays)
    if not metrics["timestamps_10ms"]:
        warnings.append(f"{path.name}: timestamps are not 0..2 s in 10 ms steps")
    if not metrics["ended_false"]:
        warnings.append(f"{path.name}: ended is not false")
    if not np.isfinite(arrays["qpos"]).all():
        warnings.append(f"{path.name}: non-finite renderer qpos")

    computed_gap = laterality_analysis._gap_metrics(arrays["xyz"], expected_side)
    gap_check = _compare_gaps(doc.get("fruit_gap"), computed_gap, expected_side)
    if not gap_check["matches"]:
        warnings.extend(f"{path.name}: fruit gap {issue}" for issue in gap_check["issues"])
    metrics["fruit_gap_check"] = gap_check
    metrics["initial_pose"] = {
        "xyz": arrays["xyz"][0].tolist(), "yaw": float(arrays["yaw"][0]),
        "qpos": arrays["qpos"][0].tolist(),
    }
    metrics["finite_frames"] = all(np.isfinite(values).all() for values in arrays.values())
    record = {
        "file": path.name, "mode": expected_mode, "seed": seed, "side": expected_side,
        "selected_type": doc.get("selected_type"), "selected_ids": doc.get("selected_ids"),
        "dp_ids": doc.get("dp_ids"), "validation": metrics,
    }
    csv_rows = []
    for i, frame in enumerate(frames):
        csv_rows.append({
            "t": float(arrays["t"][i]), "mode": expected_mode, "seed": seed, "side": expected_side,
            "DN_L": int(arrays["counts"][i, 0]), "DN_R": int(arrays["counts"][i, 1]),
            "DP_L": int(arrays["dp"][i, 0]), "DP_R": int(arrays["dp"][i, 1]),
            "x": float(arrays["xyz"][i, 0]), "y": float(arrays["xyz"][i, 1]), "z": float(arrays["xyz"][i, 2]),
            "yaw": float(arrays["yaw"][i]), "cmd": float(arrays["cmd"][i]),
        })
    return record, csv_rows


def _initial_pose_check(records: list[dict], warnings: list[str]) -> dict:
    if not records:
        return {"available": False, "matches": None}
    reference = records[0]["validation"]["initial_pose"]
    comparisons = {}
    for record in records:
        pose = record["validation"]["initial_pose"]
        matches = (
            np.allclose(pose["xyz"], reference["xyz"], rtol=0.0, atol=1e-10)
            and _close(pose["yaw"], reference["yaw"], 1e-10)
            and np.allclose(pose["qpos"], reference["qpos"], rtol=0.0, atol=1e-10)
        )
        comparisons[record["file"]] = bool(matches)
        if not matches:
            warnings.append(f"{record['file']}: initial pose differs from {records[0]['file']}")
    return {"available": True, "reference_file": records[0]["file"], "matches_by_file": comparisons,
            "all_match": all(comparisons.values())}


def _paired_seed_comparison(records: list[dict], warnings: list[str]) -> dict:
    comparisons = {}
    for side in ("left", "right"):
        pair = {
            record["mode"]: record for record in records
            if record["seed"] == SEED_FOR_PAIR and record["side"] == side and record["mode"] in ("intact", "cut")
        }
        key = f"seed{SEED_FOR_PAIR}_{side}"
        if set(pair) != {"intact", "cut"}:
            comparisons[key] = {"available": False, "present_modes": sorted(pair)}
            warnings.append(f"{key}: missing intact/cut pair; present={sorted(pair)}")
            continue
        base = pair["intact"]["validation"]
        cut = pair["cut"]["validation"]
        comparisons[key] = {
            "available": True,
            "cut_minus_intact": {
                "integrated_cmd_deg": cut["integrated_cmd_deg"] - base["integrated_cmd_deg"],
                "actual_unwrapped_yaw_change_deg": cut["actual_unwrapped_yaw_change_deg"] - base["actual_unwrapped_yaw_change_deg"],
                "signed_lateral_displacement_m": cut["signed_lateral_displacement_m"] - base["signed_lateral_displacement_m"],
                "DN_total_spikes_LR": [b - a for a, b in zip(base["spikes"]["DN"]["total_spikes_LR"], cut["spikes"]["DN"]["total_spikes_LR"])],
                "DP_total_spikes_LR": [b - a for a, b in zip(base["spikes"]["DP"]["total_spikes_LR"], cut["spikes"]["DP"]["total_spikes_LR"])],
                "DN_first_250ms_spikes_LR": [b - a for a, b in zip(base["spikes"]["DN"]["first_250ms_spikes_LR"], cut["spikes"]["DN"]["first_250ms_spikes_LR"])],
                "DP_first_250ms_spikes_LR": [b - a for a, b in zip(base["spikes"]["DP"]["first_250ms_spikes_LR"], cut["spikes"]["DP"]["first_250ms_spikes_LR"])],
                "fruit_gap_result": [base["fruit_gap_check"]["recomputed"]["first_entry_side"],
                                     cut["fruit_gap_check"]["recomputed"]["first_entry_side"]],
            },
        }
    return comparisons


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repair-gaps", action="store_true", help="atomically recompute derived fruit-gap fields from raw frames and write an audit")
    args = parser.parse_args()
    audit = repair_derived_gaps() if args.repair_gaps else None
    warnings: list[str] = []
    records: list[dict] = []
    csv_rows: list[dict] = []
    for path in sorted(REPORTS.glob("dp1m-*.json")):
        if FILE_RE.match(path.name) is None:
            continue
        inspected = _inspect(path, warnings)
        if inspected is not None:
            record, rows = inspected
            records.append(record)
            csv_rows.extend(rows)

    summary = {
        "description": "Read-only validation and scoring of available DP1m trial JSON files; no simulations run.",
        "input_count": len(records),
        "inputs": records,
        "initial_pose_check": _initial_pose_check(records, warnings),
        "paired_seed31_cut_minus_intact": _paired_seed_comparison(records, warnings),
        "warnings": warnings,
    }
    if audit is not None:
        summary["gap_audit"] = "reports/dp1m-gap-audit.json"
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "dp1m-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    with (REPORTS / "dp1m-timeseries.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps({"inputs": len(records), "warnings": len(warnings), "summary": "reports/dp1m-summary.json",
                      "timeseries": "reports/dp1m-timeseries.csv"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
