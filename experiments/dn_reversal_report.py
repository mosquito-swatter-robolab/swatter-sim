"""Independently score and render the predeclared neural-reversal records.

Usage: python experiments/dn_reversal_report.py score|render|all [--seed 107|131] [--side left|right]
This module never runs simulations; it only reads records and writes derived artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "dn-reversal"
TRIALS = OUT / "trials"
SEEDS = (107, 131)
SIDES = ("left", "right")
CONDITIONS = ("ORN", "DN_reversal")
DT, TAU, GAIN, LIMIT, ENTRY = .01, .10, 3.5, 1.5, .02


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest() -> tuple[Path, dict[str, Any], str]:
    path = OUT / "frozen-selection.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing frozen selection: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("status") != "frozen":
        raise ValueError("frozen-selection status is not 'frozen'")
    canonical = hashlib.sha256(json.dumps(
        {k: v for k, v in data.items() if k != "manifest_sha256"},
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    if data.get("manifest_sha256") != canonical:
        raise ValueError("frozen selection manifest hash mismatch")
    types = data.get("candidate_order")
    scales = data.get("scales")
    ids = data.get("candidate_ids", data.get("ids"))
    if not isinstance(types, list) or len(types) != 5 or len(set(types)) != 5:
        raise ValueError("frozen manifest must contain five unique selected types")
    if not isinstance(scales, dict) or not isinstance(ids, dict):
        raise ValueError("frozen manifest lacks scales or candidate IDs")
    for kind in types:
        scale = float(scales[kind])
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"invalid frozen scale for {kind}: {scale}")
        sides = ids.get(kind)
        if not isinstance(sides, dict) or not sides.get("left") or not sides.get("right"):
            raise ValueError(f"missing bilateral selected cell IDs for {kind}")
    return path, data, canonical


def resolve_run_id(frozen: dict[str, Any], requested: str | None, required: list[tuple[str, int, str]]) -> str:
    if requested:
        return requested
    if frozen.get("run_id"):
        return str(frozen["run_id"])
    run_ids = sorted(p.name for p in TRIALS.iterdir() if p.is_dir()) if TRIALS.exists() else []
    complete = []
    for run_id in run_ids:
        if all((TRIALS / run_id / cond / f"s{seed}-{side}.json").is_file() for cond, seed, side in required):
            complete.append(run_id)
    if len(complete) != 1:
        raise ValueError(f"could not uniquely identify run_id; complete runs={complete}; pass --run-id")
    return complete[0]


def load(condition: str, seed: int, side: str, frozen_sha: str, run_id: str) -> tuple[Path, dict[str, Any]]:
    path = TRIALS / run_id / condition / f"s{seed}-{side}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("status") != "completed" or raw.get("condition") != condition:
        raise ValueError(f"{path.name}: incomplete or wrong condition")
    if int(raw.get("seed", -1)) != seed or raw.get("odor_side", raw.get("side")) != side:
        raise ValueError(f"{path.name}: seed/odor-side mismatch")
    if raw.get("run_id") != run_id:
        raise ValueError(f"{path.name}: run_id mismatch")
    if raw.get("frozen_manifest_sha256") != frozen_sha:
        raise ValueError(f"{path.name}: frozen manifest hash mismatch")
    frames = raw.get("frames")
    if not isinstance(frames, list) or len(frames) != 201:
        raise ValueError(f"{path.name}: expected 201 frames")
    return path, raw


def pair(frame: dict[str, Any], key: str, path: Path, i: int) -> np.ndarray:
    value = np.asarray(frame.get(key), dtype=float)
    if value.shape != (2,) or not np.isfinite(value).all():
        raise ValueError(f"{path.name} frame {i}: invalid {key}")
    return value


def score_trial(condition: str, seed: int, side: str, frozen: dict[str, Any], frozen_sha: str, run_id: str) -> dict[str, Any]:
    path, raw = load(condition, seed, side, frozen_sha, run_id)
    frames = raw["frames"]
    types = frozen["candidate_order"]
    if raw.get("candidate_order") != types:
        raise ValueError(f"{path.name}: candidate order differs from frozen manifest")
    expected_ids = frozen.get("candidate_ids", frozen.get("ids"))
    if raw.get("candidate_ids") != expected_ids:
        raise ValueError(f"{path.name}: trial selected IDs differ from frozen manifest")
    scales = {k: float(v) for k, v in frozen["scales"].items()}
    t = np.empty(201); xyz = np.empty((201, 3)); yaw = np.empty(201); cmd = np.empty(201)
    inputs = np.empty((201, 2)); rates: list[np.ndarray] = []; qposes: list[np.ndarray] = []
    raw_counts: dict[str, list[np.ndarray]] = {k: [] for k in types}
    for i, frame in enumerate(frames):
        t[i] = float(frame["t"]); xyz[i] = np.asarray(frame["xyz"], dtype=float)
        yaw[i] = float(frame["yaw"]); cmd[i] = float(frame["cmd"])
        rate = np.asarray(frame["rates"], dtype=float)
        if rate.ndim != 1 or not rate.size or not np.isfinite(rate).all():
            raise ValueError(f"{path.name} frame {i}: invalid odor-rate vector")
        if rates and rate.shape != rates[0].shape:
            raise ValueError(f"{path.name} frame {i}: odor-rate dimension changed")
        rates.append(rate)
        q = np.asarray(frame.get("qpos"), dtype=float)
        if q.ndim != 1 or not q.size or not np.isfinite(q).all():
            raise ValueError(f"{path.name} frame {i}: missing/nonfinite actual qpos")
        qposes.append(q)
        if not np.isfinite(xyz[i]).all() or not np.isfinite(yaw[i]) or not np.isfinite(cmd[i]):
            raise ValueError(f"{path.name} frame {i}: nonfinite position, yaw, command, or odor rates")
        if not math.isfinite(t[i]) or abs(t[i] - i * DT) > 1e-8:
            raise ValueError(f"{path.name}: timestamps are not spaced at 10 ms")
        dn = frame.get("dn_spikes")
        if not isinstance(dn, dict) or set(dn) != set(types):
            raise ValueError(f"{path.name} frame {i}: raw per-type DN counts missing/mismatched")
        pooled = np.zeros(2)
        means = frame.get("dn_type_means", {})
        scaled = frame.get("dn_type_scaled", {})
        for kind in types:
            entry = dn[kind]
            if not isinstance(entry, dict):
                raise ValueError(f"{path.name} frame {i}: malformed {kind} counts")
            sides_counts = []
            for anatomical in SIDES:
                c = np.asarray(entry.get(anatomical), dtype=float)
                ids_for_side = expected_ids[kind][anatomical]
                if c.ndim != 1 or len(c) != len(ids_for_side) or not np.isfinite(c).all() or (c < 0).any() or not np.equal(c, np.floor(c)).all():
                    raise ValueError(f"{path.name} frame {i}: invalid {kind}/{anatomical} raw cell counts")
                sides_counts.append(c)
            mean_pair = np.asarray([x.mean() if x.size else 0.0 for x in sides_counts], dtype=float)
            if not np.allclose(np.asarray(means.get(kind), float), mean_pair, atol=1e-12):
                raise ValueError(f"{path.name} frame {i}: {kind} recorded means do not match raw counts")
            scaled_pair = mean_pair / scales[kind]
            if not np.allclose(np.asarray(scaled.get(kind), float), scaled_pair, atol=1e-12):
                raise ValueError(f"{path.name} frame {i}: {kind} scaled values do not match frozen scale")
            raw_counts[kind].append(np.array([int(round(x.sum())) for x in sides_counts], dtype=int))
            pooled += scaled_pair
        inputs[i] = pair(frame, "decoder_input", path, i)
        expected_input = (np.asarray(frame.get("orn_counts"), float) if condition == "ORN" else pooled)
        if expected_input.shape != (2,) or not np.isfinite(expected_input).all():
            raise ValueError(f"{path.name} frame {i}: malformed decoder source")
        if condition == "DN_reversal" and not np.allclose(inputs[i], pooled, atol=1e-12):
            raise ValueError(f"{path.name} frame {i}: pooled decoder input mismatch")
        if condition == "ORN":
            left, right = np.asarray(frame.get("orn_spikes_left"), float), np.asarray(frame.get("orn_spikes_right"), float)
            if left.ndim != 1 or right.ndim != 1 or not np.isfinite(left).all() or not np.isfinite(right).all():
                raise ValueError(f"{path.name} frame {i}: malformed ORN raw counts")
            means_orn = np.array([left.mean() if left.size else 0.0, right.mean() if right.size else 0.0])
            if not np.allclose(means_orn, inputs[i], atol=1e-12):
                raise ValueError(f"{path.name} frame {i}: ORN input not reconstructed from raw per-cell counts")
            expected_input = means_orn
        if not np.allclose(inputs[i], expected_input, atol=1e-12):
            raise ValueError(f"{path.name} frame {i}: decoder input differs from independent reconstruction")
        if condition == "ORN" and not np.allclose(pair(frame, "orn_counts", path, i), means_orn, atol=1e-12):
            raise ValueError(f"{path.name} frame {i}: ORN count means mismatch")
    if not np.allclose(t, np.arange(201) * DT, atol=1e-8):
        raise ValueError(f"{path.name}: timestamps must cover 0..2s in 10ms steps")
    if any(q.shape != qposes[0].shape for q in qposes):
        raise ValueError(f"{path.name}: qpos dimension changes between frames")
    import mujoco
    import dp1m_movie
    model = mujoco.MjModel.from_xml_path(str(dp1m_movie.XML))
    if qposes[0].size != model.nq:
        raise ValueError(f"{path.name}: saved qpos has {qposes[0].size} values; Flybody XML nq={model.nq}")
    # Recreate AntennaSteering from saved independent decoder inputs.
    alpha = DT / (TAU + DT); contrast = 0.0; reconstructed = np.zeros(201)
    for i in range(1, 201):
        left, right = inputs[i]
        raw_contrast = (left - right) / (left + right) if left + right else 0.0
        contrast += alpha * (raw_contrast - contrast)
        reconstructed[i] = np.clip(GAIN * contrast, -LIMIT, LIMIT)
    error = float(np.max(np.abs(reconstructed - cmd)))
    # Reuse independently implemented fruit-surface geometry from the prior report.
    sys.path.insert(0, str(ROOT / "experiments"))
    import banana_guard
    from banana_choice_gap import signed_surface_gap
    pts = np.round(np.asarray(banana_guard._banana_pts(), float), 6)
    offsets = {"left": np.array([0., -.10, 0.]), "right": np.array([0., .10, 0.])}
    dense = np.concatenate([xyz[i] + (xyz[i+1]-xyz[i]) * (np.arange(5)/5)[:, None] for i in range(200)] + [xyz[-1:]])
    dense_t = np.arange(1001) * .002
    gaps = {s: np.asarray([signed_surface_gap(p, pts + offsets[s]) for p in dense]) for s in SIDES}
    first = {s: (float(dense_t[np.flatnonzero(gaps[s] <= ENTRY)[0]]) if np.any(gaps[s] <= ENTRY) else None) for s in SIDES}
    first_side = min(((v, s) for s, v in first.items() if v is not None), default=(None, None))[1]
    outcome = "no_entry" if first_side is None else ("correct_side_first" if first_side == side else "other_side_first")
    q0 = np.asarray(raw.get("initial_qpos"), float)
    if q0.shape != qposes[0].shape or not np.allclose(q0, qposes[0], atol=1e-9):
        raise ValueError(f"{path.name}: top-level initial qpos differs from actual first frame")
    initial_xyz = raw.get("geometry", {}).get("start_xyz_m")
    if initial_xyz is not None and not np.allclose(xyz[0], initial_xyz, atol=1e-8):
        raise ValueError(f"{path.name}: first position differs from configured start")
    per_type_totals = {k: [sum(int(x[0]) for x in raw_counts[k]), sum(int(x[1]) for x in raw_counts[k])] for k in types}
    # Report cumulative decoder output independently from fruit entry. The neural
    # rule is the predeclared 2 s sum, with strict superiority on the odor side.
    odor_index = 0 if side == "left" else 1
    total_output = inputs[1:].sum(axis=0)
    neural_margin = float((total_output[odor_index] - total_output[1-odor_index]) /
                          (total_output.sum()) if total_output.sum() > 0 else 0.0)
    neural_reversal = bool(total_output[odor_index] > total_output[1-odor_index])
    entry_time = min((x for x in first.values() if x is not None), default=None)
    if entry_time is None:
        before_entry_output = total_output.copy()
        before_entry_note = "no entry by 2 s; full trace is the available pre-entry interval"
    else:
        # Include bins whose timestamps are strictly before first interpolated entry.
        cutoff = int(np.searchsorted(t, entry_time, side="left"))
        before_entry_output = inputs[1:cutoff].sum(axis=0)
        before_entry_note = "bins strictly before first interpolated fruit-surface entry"
    return {"condition": condition, "seed": seed, "side": side, "source": str(path.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha(path), "status": raw["status"], "frames": len(frames), "candidate_order": types,
        "candidate_ids": expected_ids, "qpos_nq": model.nq, "cell_counts_by_type_and_side": {k: {s: len(expected_ids[k][s]) for s in SIDES} for k in types},
        "raw_spike_totals_by_type_LR": per_type_totals,
        "neural_total_output_LR_0_to_2s": total_output.tolist(),
        "neural_odor_side_margin_0_to_2s": neural_margin,
        "neural_odor_side_reversal_0_to_2s": neural_reversal,
        "output_before_first_entry_LR": before_entry_output.tolist(),
        "output_before_entry_rule": before_entry_note,
        "first_entry_s_any_side": entry_time,
        "initial_xyz_m": xyz[0].tolist(), "initial_qpos": q0.tolist(),
        "first_decoder_input": inputs[0].tolist(), "decoder_input_trace": inputs.tolist(),
        "recorded_command_trace_rad_s": cmd.tolist(), "reconstructed_command_trace_rad_s": reconstructed.tolist(),
        "max_abs_command_reconstruction_error": error,
        "command_reconstruction_pass": error <= 1e-6, "signed_yaw_change_deg": float(np.rad2deg(np.unwrap(yaw)[-1]-np.unwrap(yaw)[0])),
        "integrated_cmd_deg": float(np.rad2deg(np.sum(cmd[1:]*DT))), "first_entry_s": first,
        "minimum_surface_gap_m": {s: float(gaps[s].min()) for s in SIDES}, "first_entry_side": first_side,
        "result": outcome, "success": outcome == "correct_side_first", "geometry": raw.get("geometry"),
        "decoder": raw.get("decoder"), "_inputs": inputs, "_cmd": cmd, "_xyz": xyz, "_yaw": yaw,
        "_qpos": qposes, "_frames": frames, "_raw": raw}


def score(requested_run_id: str | None = None) -> dict[str, Any]:
    manifest_path, frozen, frozen_sha = manifest()
    required = [(c, seed, side) for seed in SEEDS for side in SIDES for c in CONDITIONS]
    run_id = resolve_run_id(frozen, requested_run_id, required)
    scored = [score_trial(c, seed, side, frozen, frozen_sha, run_id) for seed in SEEDS for side in SIDES for c in CONDITIONS]
    training_audit: dict[str, Any] = {}
    prior_info = frozen.get("input_files", {}).get("prior_frozen_selection", {})
    prior_path = ROOT / str(prior_info.get("path", ""))
    if not prior_path.is_file() or sha(prior_path) != prior_info.get("file_sha256"):
        raise ValueError("prior frozen selection is missing or its source hash differs")
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    prior_rows = prior.get("ranked_activity_candidates", [])
    candidate_rows = {str(item.get("type")): item for item in prior_rows}
    for kind in frozen["candidate_order"]:
        item = candidate_rows.get(kind)
        if item is None or not isinstance(item.get("per_condition"), dict):
            raise ValueError(f"prior frozen selection lacks raw training marginals for {kind}")
        raw_marginals = item["per_condition"]
        sums = []
        for key, values in raw_marginals.items():
            left = float(values["left_mean_spikes"])
            right = float(values["right_mean_spikes"])
            recorded_sum = float(values.get("mean_spike_sum", left + right))
            if not math.isclose(left + right, recorded_sum, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"frozen training raw means do not reconstruct sum for {kind}/{key}")
            sums.append(left + right)
        recomputed = float(np.mean(sums))
        frozen_scale = float(frozen["scales"][kind])
        if not math.isclose(recomputed, frozen_scale, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"training scale differs from frozen raw means for {kind}: {recomputed} vs {frozen_scale}")
        normalized_conditions = {}
        for key, values in raw_marginals.items():
            normalized_conditions[key] = {
                "normalized_left": float(values["left_mean_spikes"]) / frozen_scale,
                "normalized_right": float(values["right_mean_spikes"]) / frozen_scale,
                "raw_left_mean_spikes_per_cell": float(values["left_mean_spikes"]),
                "raw_right_mean_spikes_per_cell": float(values["right_mean_spikes"]),
            }
        training_audit[kind] = {"raw_per_condition_marginals": raw_marginals,
            "normalized_per_condition_marginals": normalized_conditions,
            "scale_recomputed_from_raw_means": recomputed, "frozen_scale": frozen_scale,
            "scale_matches": True}
    reconstructed_training = {}
    for key, expected in frozen.get("training_conditions", {}).items():
        left = sum(training_audit[k]["normalized_per_condition_marginals"][key]["normalized_left"]
                   for k in frozen["candidate_order"])
        right = sum(training_audit[k]["normalized_per_condition_marginals"][key]["normalized_right"]
                    for k in frozen["candidate_order"])
        odor = key.rsplit("-", 1)[-1]
        ipsi, contra = (left, right) if odor == "left" else (right, left)
        margin = (ipsi - contra) / (ipsi + contra) if ipsi + contra > 0 else 0.0
        checks = {"summed_normalized_left": math.isclose(left, float(expected["summed_normalized_left"]), rel_tol=0, abs_tol=1e-12),
                  "summed_normalized_right": math.isclose(right, float(expected["summed_normalized_right"]), rel_tol=0, abs_tol=1e-12),
                  "ipsilateral_margin": math.isclose(margin, float(expected["ipsilateral_margin"]), rel_tol=0, abs_tol=1e-12)}
        if not all(checks.values()):
            raise ValueError(f"selected raw training means do not reconstruct frozen training marginal {key}: {checks}")
        reconstructed_training[key] = {"summed_normalized_left": left, "summed_normalized_right": right,
            "ipsilateral_margin": margin, "matches_frozen_training_conditions": checks}
    by = {(r["seed"], r["side"], r["condition"]): r for r in scored}
    pairs = []
    for seed in SEEDS:
        for side in SIDES:
            orn, pool = by[(seed, side, "ORN")], by[(seed, side, "DN_reversal")]
            checks = {
                "initial_position_match": bool(np.allclose(orn["_xyz"][0], pool["_xyz"][0], atol=1e-8)),
                "initial_pose_match": bool(np.allclose(orn["_qpos"][0], pool["_qpos"][0], atol=1e-8)),
                "first_input_match": bool(np.allclose(orn["_inputs"][0], pool["_inputs"][0], atol=1e-12)),
                "geometry_match": orn.get("geometry") == pool.get("geometry"),
                "duration_and_timestep_match": (orn["_raw"].get("duration_s"), orn["_raw"].get("dt_s")) ==
                    (pool["_raw"].get("duration_s"), pool["_raw"].get("dt_s")),
                "command_reconstruction_both_pass": orn["command_reconstruction_pass"] and pool["command_reconstruction_pass"],
            }
            if not all(checks.values()):
                raise ValueError(f"paired s{seed}-{side} failed parity/reconstruction: {checks}")
            pair_record = {k: v for k, v in orn.items() if not k.startswith("_")}
            pair_record["paired_DN_reversal"] = {k: v for k, v in pool.items() if not k.startswith("_")}
            pair_record["initial_parity"] = checks
            pairs.append(pair_record)
    counts = {c: {name: sum(r["condition"] == c and r["result"] == name for r in scored)
                  for name in ("correct_side_first", "other_side_first", "no_entry", "tie")} for c in CONDITIONS}
    return {"status": "completed", "experiment": "predeclared reversing five-type descending-neuron steering", "created_by": Path(__file__).name,
        "frozen_selection": str(manifest_path.relative_to(ROOT)).replace("\\", "/"), "frozen_selection_sha256": frozen_sha,
        "frozen_selection_file_sha256": sha(manifest_path),
        "candidate_order": frozen["candidate_order"], "scales": frozen["scales"], "run_id": run_id, "expected_trials": 8,
        "training_marginals_audit": training_audit,
        "training_condition_reconstruction": reconstructed_training,
        "training_marginal_note": "Per-type per-condition raw means come from the hash-verified prior frozen selection; normalized values are independently reconstructed with this reversal's frozen scales and can be compared with training_conditions.",
        "neural_reversal_counts": {"reversed": sum(bool(r["neural_odor_side_reversal_0_to_2s"]) for r in scored),
                                   "trials": len(scored)},
        "entry_rule": "first interpolated 2 cm fruit-surface entry by 2 s", "result_counts": counts,
        "pairs": pairs,
        "interpretation_limit": "Four matched pairs across two held-out seeds; neural reversal and fruit entry are separate outcomes conditional on the frozen population and controller."}


def write_score(report: dict[str, Any]) -> None:
    derived = OUT / "derived" / report["run_id"]
    derived.mkdir(parents=True, exist_ok=True)
    clean = json.loads(json.dumps(report, allow_nan=False))
    temp = derived / "summary.json.tmp"
    temp.write_text(json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, derived / "summary.json")
    fields = ["condition", "seed", "side", "result", "success", "first_entry_side", "first_entry_s", "minimum_surface_gap_m",
              "max_abs_command_reconstruction_error", "source", "source_sha256"]
    rows = []
    for p in report["pairs"]:
        for c, r in (("ORN", p), ("DN_reversal", p["paired_DN_reversal"])):
            rows.append({"condition": c, **{k: r.get(k) for k in fields if k != "condition"}})
    with (derived / "summary.csv.tmp").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    os.replace(derived / "summary.csv.tmp", derived / "summary.csv")


def _decode_video(path: Path) -> tuple[int, dict[str, Any]]:
    probe = shutil.which("ffprobe"); ffmpeg = shutil.which("ffmpeg")
    if not probe or not ffmpeg:
        raise RuntimeError("ffprobe/ffmpeg missing; full movie decode cannot be verified")
    meta = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
        "stream=nb_read_frames,codec_name,width,height", "-of", "json", str(path)], capture_output=True, text=True, check=True)
    stream = json.loads(meta.stdout)["streams"][0]
    frames = int(stream.get("nb_read_frames", -1))
    subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"], capture_output=True, check=True)
    return frames, stream


def render(selected_seeds: tuple[int, ...] = SEEDS, selected_sides: tuple[str, ...] = SIDES,
           requested_run_id: str | None = None) -> list[dict[str, Any]]:
    # Use the project's established camera and NVIDIA-preferring renderer. Adapt the
    # renderer's candidate channel to the explicitly normalized five-type signal.
    sys.path.insert(0, str(ROOT / "experiments"))
    import multiseed_dn as renderer
    frozen_path, frozen, frozen_sha = manifest()
    required = [(c, seed, side) for seed in selected_seeds for side in selected_sides for c in CONDITIONS]
    run_id = resolve_run_id(frozen, requested_run_id, required)
    result = []
    temp_dir = OUT / ".render-inputs"; temp_dir.mkdir(parents=True, exist_ok=True)
    original_make_frame = renderer._make_frame
    original_nvenc = renderer._NVENC_AVAILABLE
    def truthful_frame(raw: dict[str, Any], arrays: dict[str, Any], index: int, fly: Any, label: str) -> Any:
        image = original_make_frame(raw, arrays, index, fly, label)
        from PIL import ImageDraw
        import dp1m_movie as movie
        draw = ImageDraw.Draw(image)
        is_pool = raw.get("condition") == "DN_reversal"
        draw.rectangle((24, 670, 900, 708), fill=movie.PANEL)
        title = ("누적 reversing DN signal · sum of five normalized type means (unitless)" if is_pool
                 else "누적 ORN 입력 · mean spikes per ORN cell per 10 ms bin")
        draw.text((40, 679), title, font=movie.F[15], fill=movie.INK)
        draw.rectangle((65, 839, 1360, 863), fill=movie.PANEL)
        pooled = arrays["counts"]
        cum_pool = np.sum(pooled[:index + 1], axis=0)
        cum_dp = np.sum(arrays["dp"][:index + 1], axis=0)
        if is_pool:
            left_note = f"reversing normalized · cumulative L {cum_pool[0]:.2f} / R {cum_pool[1]:.2f} (unitless)"
        else:
            left_note = f"ORN mean · cumulative L {cum_pool[0]:.2f} / R {cum_pool[1]:.2f} spikes/cell/bin"
        draw.text((80, 845), left_note, font=movie.F[11], fill=movie.BLUE)
        draw.text((560, 845), f"DP1m adPN actual cumulative spikes L {cum_dp[0]:.0f} / R {cum_dp[1]:.0f}", font=movie.F[11], fill=movie.PURPLE)
        # The base renderer shares one y scale between pooled values and DP counts.
        # Add a separate, independently autoscaled decoder-input trace so small
        # normalized DN values remain visible without altering the recorded signal.
        draw.rounded_rectangle((1035, 405, 1418, 650), radius=8, fill=movie.PANEL, outline=movie.GRID, width=1)
        unit = "unitless / 10 ms bin" if is_pool else "mean spikes/cell / 10 ms bin"
        draw.text((1048, 414), f"Decoder input · {unit}", font=movie.F[11], fill=movie.INK)
        x0, x1, y0, y1 = 1070, 1400, 455, 615
        draw.rectangle((x0, y0, x1, y1), outline=movie.GRID)
        history = np.asarray([f["decoder_input"] for f in raw["frames"][:index + 1]], dtype=float)
        max_input = max(float(np.max(np.abs(history))), 1e-12)
        draw.line((x0, (y0+y1)//2, x1, (y0+y1)//2), fill=movie.GRID, width=1)
        for side_i, color in ((0, movie.BLUE), (1, movie.ORANGE)):
            coords = []
            for j, value in enumerate(history[:, side_i]):
                xx = x0 + (x1-x0) * j / max(1, len(history)-1)
                yy = (y0+y1)/2 - value/max_input * (y1-y0)*.43
                coords.append((xx, yy))
            if len(coords) > 1:
                draw.line(coords, fill=color, width=3)
        draw.text((x0+4, y1+4), "0 s", font=movie.F[11], fill=movie.MUTED)
        draw.text((x1, y1+4), f"{raw['frames'][index]['t']:.1f} s", font=movie.F[11], fill=movie.MUTED, anchor="ra")
        draw.text((x0+8, y0+5), f"max abs {max_input:.3g}", font=movie.F[11], fill=movie.MUTED)
        draw.text((x1-58, y0+5), "L", font=movie.F[11], fill=movie.BLUE)
        draw.text((x1-28, y0+5), "R", font=movie.F[11], fill=movie.ORANGE)
        return image
    renderer._make_frame = truthful_frame
    try:
        log_path = OUT / "logs" / run_id / "render.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with renderer.Logger(log_path, mode="a") as log:
            for seed in selected_seeds:
                for side in selected_sides:
                    for condition in CONDITIONS:
                        source, raw = load(condition, seed, side, frozen_sha, run_id)
                        frames = raw["frames"]
                        if any(not isinstance(f.get("qpos"), list) or not np.isfinite(np.asarray(f["qpos"], float)).all() for f in frames):
                            raise ValueError(f"{source.name}: actual finite qpos required for rendering")
                        # Existing renderer sums the two candidate channels over time;
                        # each bin here is the equal-weight mean of per-type means / scale.
                        display_label = ("ORN CONTROL · six-ORN mean" if condition == "ORN"
                                         else "DN REVERSAL · five-type reversing sum")
                        render_raw = dict(raw); render_raw["candidate_type"] = display_label
                        render_raw["candidate_cell_count"] = {"left": sum(len(frozen["candidate_ids"][k]["left"]) for k in frozen["candidate_order"]),
                                                               "right": sum(len(frozen["candidate_ids"][k]["right"]) for k in frozen["candidate_order"])}
                        for f in frames:
                            f["counts"] = list(f["decoder_input"] if condition == "DN_reversal" else f["orn_counts"])
                            f["dp"] = list(f.get("dp", [0, 0]))
                        temp = temp_dir / f"{condition}-s{seed}-{side}.json"
                        temp.write_text(json.dumps(render_raw, allow_nan=False), encoding="utf-8")
                        target = OUT / "videos" / run_id / condition / f"s{seed}-{side}.mp4"
                        try:
                            renderer._render_one(temp, target, display_label, log)
                            nframes, stream = _decode_video(target)
                            if nframes != 201:
                                raise ValueError(f"{target.name}: decoded {nframes} frames, expected 201")
                            result.append({"condition": condition, "seed": seed, "side": side,
                                "source": str(source.relative_to(ROOT)).replace("\\", "/"), "video": str(target.relative_to(ROOT)).replace("\\", "/"),
                                "log": str((OUT / "logs" / run_id / condition / f"s{seed}-{side}.log").relative_to(ROOT)).replace("\\", "/"),
                                "status": "rendered_and_full_decoded", "decoded_frames": nframes, "video_stream": stream,
                                "render_log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
                                "candidate_plot_units": ("cumulative mean spikes per ORN cell per 10 ms bin" if condition == "ORN"
                                    else "cumulative sum across five type-specific normalized mean signals; each type weighted 1, unitless"),
                                "purple_plot_units": "cumulative actual DP1m adPN spikes, summed from 10 ms bins"})
                        finally:
                            temp.unlink(missing_ok=True)
    finally:
        renderer._make_frame = original_make_frame
        renderer._NVENC_AVAILABLE = original_nvenc
        temp_dir.rmdir()
    derived = OUT / "derived" / run_id
    derived.mkdir(parents=True, exist_ok=True)
    (derived / "render-status.json").write_text(json.dumps({"status": "completed" if result and all(x["status"] == "rendered_and_full_decoded" for x in result) else "incomplete",
        "videos": result}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("score", "render", "all"))
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--side", choices=SIDES, action="append")
    parser.add_argument("--run-id", help="select an exact frozen trial run when multiple exist")
    args = parser.parse_args(argv)
    try:
        report = score(args.run_id) if args.command in ("score", "all") else None
        if report is not None:
            write_score(report)
        videos = render(tuple(args.seed or SEEDS), tuple(args.side or SIDES), args.run_id) if args.command in ("render", "all") else None
        print(json.dumps({"summary": str(OUT / "derived" / report["run_id"] / "summary.json") if report else None,
            "pairs": len(report["pairs"]) if report else None, "videos": videos}, indent=2, ensure_ascii=False))
    except Exception as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

