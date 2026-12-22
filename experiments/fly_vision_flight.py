"""Five-second Flybody flights with recorded compound-eye vision and retina inputs.
Run one trial per process; images are captured at each pre-step body pose.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
for _path in (ROOT, EXP):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

SEEDS = (227,)
CONDITIONS = ("left", "right", "blank")
SIDES = ("left", "right")
DT_S = 0.010
DURATION_S = 5.0
GAP_DT_S = 0.002
THRESHOLD_M = 0.020
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
PN_TYPES = tuple(f"{name.removeprefix('ORN_')}_{suffix}" for name in ORN_TYPES
                 for suffix in ("adPN", "lPN", "vPN", "lvPN", "ilPN"))
OUT = ROOT / "reports" / "fly-vision" / "flight"
SCREEN_MANIFEST = ROOT / "reports" / "radial-blank" / "screen" / "frozen-selection.json"
VISUAL_COLUMN_CACHE = ROOT / "reports" / "fly-vision" / "retina-column-map-v2.json"
EXPERIMENT_ID = "fly-vision-radial-flight"


def _sha_json(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_manifest() -> dict[str, Any]:
    if not SCREEN_MANIFEST.is_file():
        raise ValueError(f"missing frozen blank-screen manifest: {SCREEN_MANIFEST}")
    frozen = json.loads(SCREEN_MANIFEST.read_text(encoding="utf-8"))
    if frozen.get("status") != "frozen":
        raise ValueError("blank-screen manifest is not frozen")
    expected = _sha_json({k: v for k, v in frozen.items() if k != "manifest_sha256"})
    if not frozen.get("manifest_sha256") or frozen["manifest_sha256"] != expected:
        raise ValueError("blank-screen frozen manifest SHA-256 mismatch")
    if not 1 <= len(frozen.get("selected_types", [])) <= 2:
        raise ValueError("frozen manifest must identify one or two DN types")
    if not all(name in frozen.get("selected_ids", {})
               for name in frozen["selected_types"]):
        raise ValueError("frozen manifest lacks selected candidate IDs")
    return frozen


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _stem(seed: int, condition: str, mode: str) -> str:
    return f"s{seed}-{condition}-{mode}"


def _ended(fly: Any) -> bool:
    value = getattr(fly, "ended", False)
    return bool(value() if callable(value) else value)


def _close_fly(fly: Any) -> None:
    owner = getattr(fly, "env", getattr(fly, "_env", None))
    close = getattr(owner, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _run_trial(seed: int, condition: str, mode: str) -> dict[str, Any]:
    import banana_connectome as connectome
    import banana_guard as guard
    import dn_reversal
    import flybody_wing
    import flywire783
    import radial_range
    import virtual_gas
    from antenna_steering import AntennaSteering
    from fly_eyes import EyeScene
    from fly_retina import Retina
    from banana_choice_gap import signed_surface_gap

    frozen = _read_manifest()
    np.random.seed(seed)
    fruit = np.asarray(guard.FRUIT, dtype=float)
    start = fruit + np.array([0.50, 0.0, 0.0])
    source = None if condition == "blank" else fruit + np.array(
        [0.0, -0.10 if condition == "left" else 0.10, 0.0])
    fruit_points = np.round(np.asarray(guard._banana_pts(), dtype=float), 6)
    surfaces = {"left": fruit_points + np.array([0.0, -0.10, 0.0]),
                "right": fruit_points + np.array([0.0, 0.10, 0.0])}
    brain = flywire783.Brain(str(ROOT), seed, orn_types=ORN_TYPES)
    fly = flybody_wing.Fly(str(ROOT), start, math.pi)
    decoder = AntennaSteering()
    eyes = EyeScene(fly)
    retina = Retina(brain)
    ids, _types, _sides, _classes = dn_reversal._metadata()
    id_to_index = {root_id: i for i, root_id in enumerate(ids)}
    dn_indices: dict[str, dict[str, np.ndarray]] = {}
    for name in frozen["selected_types"]:
        dn_indices[name] = {}
        for side in SIDES:
            cell_ids = frozen["selected_ids"][name][side]
            missing = [root_id for root_id in cell_ids if root_id not in id_to_index]
            if missing:
                raise ValueError(f"frozen DN IDs missing from connectome: {name}/{side}: {missing}")
            ix = np.asarray([id_to_index[root_id] for root_id in cell_ids], dtype=int)
            if not len(ix):
                raise ValueError(f"empty frozen DN population: {name}/{side}")
            dn_indices[name][side] = ix

    orn_l = np.concatenate([brain.type_indices[n][brain.sides[brain.type_indices[n]] == "left"] for n in ORN_TYPES])
    orn_r = np.concatenate([brain.type_indices[n][brain.sides[brain.type_indices[n]] == "right"] for n in ORN_TYPES])
    if not len(orn_l) or not len(orn_r):
        raise ValueError("expected bilateral measured ORN populations")
    pn_indices = {n: {
        side: brain.type_indices.get(n, np.empty(0, dtype=int))[
            brain.sides[brain.type_indices.get(n, np.empty(0, dtype=int))] == side]
        for side in SIDES} for n in PN_TYPES}
    pn_indices = {n: pair for n, pair in pn_indices.items() if pair["left"].size and pair["right"].size}

    xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
    yaw = float(fly.yaw())
    previous_xyz = xyz.copy()
    minimum = {key: float(signed_surface_gap(xyz, points)) for key, points in surfaces.items()}
    entries: dict[str, float | None] = {key: (0.0 if gap <= THRESHOLD_M else None) for key, gap in minimum.items()}
    first_entry = 0.0 if any(v is not None for v in entries.values()) else None
    frames: list[dict[str, Any]] = []
    expected_frames = int(round(DURATION_S / DT_S)) + 1
    stem = _stem(seed, condition, mode)
    out = OUT / f"{stem}.json"
    log = OUT / f"{stem}.log"
    image_path = OUT / f"{stem}-eyes.npz"
    eye_left: list[np.ndarray] = []
    eye_right: list[np.ndarray] = []
    eye_pose_xyz: list[np.ndarray] = []
    eye_pose_yaw: list[float] = []
    initial_images = eyes.capture(fly, visible="both")
    eye_left.append(np.asarray(initial_images[0], dtype=np.uint8))
    eye_right.append(np.asarray(initial_images[1], dtype=np.uint8))
    eye_pose_xyz.append(xyz.copy())
    eye_pose_yaw.append(yaw)
    OUT.mkdir(parents=True, exist_ok=True)
    log.write_text(f"experiment={EXPERIMENT_ID} seed={seed} condition={condition} mode={mode} duration_s=5.000 "
                   "start_offset_m=0.500 robot=off forced_dn_spikes=false\n", encoding="utf-8")

    def payload(status: str) -> dict[str, Any]:
        first_side = (min((side for side, value in entries.items() if value is not None),
                          key=lambda side: entries[side]) if first_entry is not None else None)
        if condition == "blank":
            outcome = "blank_no_entry" if first_entry is None else "blank_scoring_surface_entry"
        elif first_entry is None:
            outcome = "no_entry"
        else:
            outcome = "target_first" if first_side == condition else "other_fruit_first"
        return {
            "schema_version": 1, "experiment_id": EXPERIMENT_ID,
            "trial_id": _stem(seed, condition, mode), "seed": seed,
            "condition": condition, "mode": mode,
            "condition_label": ("No odor source; bilateral visual scene; ORN input fixed to zero" if condition == "blank"
                                else f"Radial fruit plume on {condition} side; bilateral visual scene and normal ORN input"),
            "status": status,
            "metadata": {
                "dt_s": DT_S, "duration_limit_s": DURATION_S, "interpolation_dt_s": GAP_DT_S,
                "threshold_m": THRESHOLD_M, "plume_scale_m": 0.50,
                "source_xyz_m": None if source is None else source.tolist(),
                "source_offset_m": None if source is None else [0.0, -0.10 if condition == "left" else 0.10, 0.0],
                "start_xyz_m": start.tolist(), "initial_yaw_rad": math.pi,
                "speed_m_s": connectome.SPEED_M_S,
                "banana_surface_xyz_m": {key: value.tolist() for key, value in surfaces.items()},
                "blank_definition": "No odor source; the two scored banana surfaces are odorless; raw antenna pair fixed at [0, 0].",
                "sensor_model": "radial_range.sample_sensor_pair from current pre-step body pose; exp(-distance / 0.50 m)",
                "sensor_encoder": "virtual_gas.encode_sensor_pair; blank receives (0.0, 0.0)",
                "odor_input_applied": condition != "blank",
                "orn_types": list(ORN_TYPES), "pn_types_recorded": list(pn_indices),
                "robot": "off", "forced_dn_spikes": False,
                "vision": {"renderer": "fly_eyes.EyeScene", "retina": "fly_retina.Retina",
                           "mode": mode,
                           "mode_semantics": ("per-eye captured RGB is sampled through v2 Voronoi local luminance receptive fields"
                                              if mode == "vision" else
                                              "binocular grand-mean luminance is applied equally to both eyes; captured images are reference only"),
                           "uniform_images_are_reference_only": mode == "uniform",
                           "column_map_cache": str(VISUAL_COLUMN_CACHE.relative_to(ROOT)).replace("\\", "/"),
                           "column_map_sha256": _sha_file(VISUAL_COLUMN_CACHE) if VISUAL_COLUMN_CACHE.is_file() else None,
                           "eye_image_npz": str(image_path.relative_to(ROOT)).replace("\\", "/"),
                           "image_capture_alignment": "Each sensory image is rendered at the pose immediately before its brain step; activity is stored in the subsequent pose frame."},
                "frozen_candidate_order": frozen["selected_types"],
                "frozen_candidate_ids": frozen["selected_ids"], "frozen_scales": frozen.get("scales", {name: 1.0 for name in frozen["selected_types"]}),
                "frozen_manifest_path": str(SCREEN_MANIFEST.relative_to(ROOT)).replace("\\", "/"),
                "frozen_manifest_sha256": frozen["manifest_sha256"],
                "decoder": {"class": "AntennaSteering", "tau_s": decoder.tau, "gain": decoder.gain,
                            "limit": decoder.limit,
                            "input": "sum of selected per-type side means; screen manifest scales are 1.0 (no scaling)"},
                "references": {"radial_geometry": "experiments/radial_range.py",
                               "frozen_pool": "experiments/radial_blank_screen.py"},
            },
            "result": {"entry_time_s": first_entry, "entry_time_s_by_side": entries,
                       "first_entry_side": first_side, "minimum_gap_m": minimum, "outcome": outcome,
                       "expected_frames": expected_frames, "recorded_frames": len(frames),
                       "complete": status == "duration_reached" and len(frames) == expected_frames},
            "frames": frames,
        }

    try:
        sensors = ((0.0, 0.0) if source is None else radial_range.sample_sensor_pair(xyz, yaw, source))
        rates = virtual_gas.encode_sensor_pair(*sensors)
        frames.append({"t_s": 0.0, "xyz_m": xyz.tolist(), "yaw_rad": yaw,
            "fly_qpos": np.asarray(fly.data.qpos, dtype=float).reshape(-1).tolist(),
            "sensor_raw_normalized_lr": list(map(float, sensors)), "sensor_used_normalized_lr": list(map(float, sensors)),
            "rates_applied_hz_lr": list(map(float, rates)), "orn_spikes_left_per_cell": [0] * len(orn_l),
            "orn_spikes_right_per_cell": [0] * len(orn_r), "orn_rate_left_hz": 0.0, "orn_rate_right_hz": 0.0,
            "pn_type_means": {n: [0.0, 0.0] for n in pn_indices},
            "dn_type_means": {n: [0.0, 0.0] for n in frozen["selected_types"]},
            "dn_type_scaled": {n: [0.0, 0.0] for n in frozen["selected_types"]},
            "pool_LR": [0.0, 0.0], "decoder_input": [0.0, 0.0], "cmd_yaw_rate_rad_s": 0.0,
            "surface_gap_m_lr": [minimum["left"], minimum["right"]],
            "retina": None, "retina_record_status": "initial_pose_no_sensory_step",
            "neural_record_status": "initial_pose_no_brain_step"})
        _atomic_json(out, payload("running"))
        status = "running"
        total_steps = int(round(DURATION_S / DT_S))
        for step in range(1, total_steps + 1):
            sensory_pose_xyz = xyz.copy()
            sensory_pose_yaw = yaw
            images = eyes.capture(fly, visible="both")
            left_image, right_image = (np.asarray(images[0], dtype=np.uint8), np.asarray(images[1], dtype=np.uint8))
            eye_left.append(left_image.copy())
            eye_right.append(right_image.copy())
            eye_pose_xyz.append(sensory_pose_xyz.copy())
            eye_pose_yaw.append(sensory_pose_yaw)
            sensors = ((0.0, 0.0) if source is None else radial_range.sample_sensor_pair(xyz, yaw, source))
            rates = virtual_gas.encode_sensor_pair(*sensors)
            retina.apply(images, dt=DT_S, mode=mode)
            before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
            brain.step(*rates, ms=10, read_orn=True)
            visual_record = retina.record()
            delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
            ol, or_ = [int(delta[i]) for i in orn_l], [int(delta[i]) for i in orn_r]
            dn_means: dict[str, list[float]] = {}
            dn_scaled: dict[str, list[float]] = {}
            pool = [0.0, 0.0]
            for name in frozen["selected_types"]:
                means = [sum(int(delta[i]) for i in dn_indices[name][side]) / len(dn_indices[name][side])
                         for side in SIDES]
                dn_means[name] = means
                dn_scaled[name] = [means[i] / float(frozen.get("scales", {}).get(name, 1.0)) for i in range(2)]
                pool[0] += dn_scaled[name][0]
                pool[1] += dn_scaled[name][1]
            pn_means = {n: [sum(int(delta[i]) for i in pair[side]) / pair[side].size for side in SIDES]
                        for n, pair in pn_indices.items()}
            decoder_input = pool.copy()
            cmd = float(decoder.step([pool[0]], [pool[1]], 1.0, DT_S))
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
            if first_entry is None and any(v is not None for v in entries.values()):
                first_entry = min(v for v in entries.values() if v is not None)
            frames.append({"t_s": step * DT_S, "xyz_m": new_xyz.tolist(), "yaw_rad": float(fly.yaw()),
                "fly_qpos": np.asarray(fly.data.qpos, dtype=float).reshape(-1).tolist(),
                "sensor_raw_normalized_lr": list(map(float, sensors)), "sensor_used_normalized_lr": list(map(float, sensors)),
                "rates_applied_hz_lr": list(map(float, rates)), "orn_spikes_left_per_cell": ol,
                "orn_spikes_right_per_cell": or_, "orn_rate_left_hz": float(brain.orn_rates[0]),
                "orn_rate_right_hz": float(brain.orn_rates[1]), "pn_type_means": pn_means,
                "dn_type_means": dn_means, "dn_type_scaled": dn_scaled, "pool_LR": pool,
                "decoder_input": decoder_input, "cmd_yaw_rate_rad_s": cmd,
                "surface_gap_m_lr": [float(signed_surface_gap(new_xyz, surfaces[s])) for s in SIDES],
                "vision_input_pose_xyz_m": sensory_pose_xyz.tolist(),
                "vision_input_pose_yaw_rad": sensory_pose_yaw,
                "retina": visual_record})
            xyz, yaw, previous_xyz = new_xyz, float(fly.yaw()), new_xyz.copy()
            if step % 50 == 0:
                _atomic_json(out, payload("running"))
                with log.open("a", encoding="utf-8") as stream:
                    stream.write(f"progress t={step * DT_S:.2f}s entry={first_entry} cmd={cmd:+.5f} xyz={new_xyz.tolist()} yaw={yaw:+.5f}\n")
            if _ended(fly):
                status = "duration_reached" if step == total_steps else "flight_terminated"
                break
        if status == "running":
            status = "duration_reached"
        if not (len(eye_left) == len(eye_right) == len(eye_pose_xyz) == len(eye_pose_yaw) == len(frames)):
            raise RuntimeError("captured eye-image count does not match recorded flight frames")
        for index in range(len(frames)):
            prior = frames[max(0, index - 1)]
            if not np.allclose(eye_pose_xyz[index], prior["xyz_m"], rtol=0, atol=1e-10):
                raise RuntimeError(f"eye image {index} was not captured at the aligned previous pose")
            if abs(eye_pose_yaw[index] - float(prior["yaw_rad"])) > 1e-10:
                raise RuntimeError(f"eye image {index} yaw does not match its aligned previous pose")
            if index and (not np.allclose(frames[index]["vision_input_pose_xyz_m"], prior["xyz_m"], rtol=0, atol=1e-10)
                          or abs(float(frames[index]["vision_input_pose_yaw_rad"]) - float(prior["yaw_rad"])) > 1e-10):
                raise RuntimeError(f"retina input at frame {index} is not aligned to the previous body pose")
        np.savez_compressed(image_path, left=np.stack(eye_left), right=np.stack(eye_right),
                            capture_pose_xyz_m=np.stack(eye_pose_xyz),
                            capture_pose_yaw_rad=np.asarray(eye_pose_yaw, dtype=np.float64),
                            t_s=np.arange(len(eye_left), dtype=np.float64) * DT_S)
        doc = payload(status)
        _atomic_json(out, doc)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"finished status={status} frames={len(frames)}/{expected_frames} entry={first_entry}\n")
        return doc
    finally:
        eyes.close()
        _close_fly(fly)
        gc.collect()


def cmd_trial(args: argparse.Namespace) -> int:
    import radial_range
    import virtual_gas
    virtual_gas.validate_encoder_equivalence()
    radial_range.validate_sampler_equivalence()
    out = OUT / f"{_stem(args.seed, args.condition, args.mode)}.json"
    log = OUT / f"{_stem(args.seed, args.condition, args.mode)}.log"
    video = OUT / f"{_stem(args.seed, args.condition, args.mode)}.mp4"
    images = OUT / f"{_stem(args.seed, args.condition, args.mode)}-eyes.npz"
    if any(p.exists() for p in (out, log, video, images)):
        print(f"ERROR refusing to overwrite existing outputs: {out}", file=sys.stderr)
        return 1
    document = _run_trial(args.seed, args.condition, args.mode)
    print(json.dumps({"trial_id": document["trial_id"], "status": document["status"], "json": str(out)}, indent=2))
    return 0 if document["status"] == "duration_reached" and document["result"].get("complete") else 1


def cmd_render(args: argparse.Namespace) -> int:
    import fly_vision_movie
    source = OUT / f"{_stem(args.seed, args.condition, args.mode)}.json"
    video = OUT / f"{_stem(args.seed, args.condition, args.mode)}.mp4"
    if not source.is_file():
        print(f"ERROR missing trial record: {source}", file=sys.stderr)
        return 1
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
        fly_vision_movie.render_trial(document, video)
    except Exception as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"trial_id": document.get("trial_id"), "video": str(video)}, indent=2))
    return 0


def _audit_trial(seed: int, condition: str, mode: str) -> dict[str, Any]:
    """Independently reconstruct sensory inputs, steering, and 2 cm surface entry."""
    import fly_vision_movie
    import pandas as pd
    import fly_visual_columns
    import radial_range
    import virtual_gas
    import banana_guard as guard
    from fly_retina import (DRIVE_HIGH_GAPS, DRIVE_LOW_GAPS, REFRESH_S, TAU_G_S,
                            V_THRESHOLD_MV, V_REST_MV)
    from antenna_steering import AntennaSteering
    from banana_choice_gap import signed_surface_gap

    record_path = OUT / f"{_stem(seed, condition, mode)}.json"
    if not record_path.is_file():
        raise FileNotFoundError(record_path)
    doc = json.loads(record_path.read_text(encoding="utf-8"))
    frames, metadata, result = doc.get("frames", []), doc.get("metadata", {}), doc.get("result", {})
    issues: list[str] = []
    def require(ok: bool, message: str) -> None:
        if not ok:
            issues.append(message)

    require(doc.get("experiment_id") == EXPERIMENT_ID, "wrong experiment id")
    require(doc.get("seed") == seed and doc.get("condition") == condition and doc.get("mode") == mode,
            "seed/condition/mode mismatch")
    require(metadata.get("vision", {}).get("mode") == mode, "mode differs from vision metadata")
    expected_mode_text = ("per-eye captured RGB is sampled through v2 Voronoi local luminance receptive fields" if mode == "vision" else
                          "binocular grand-mean luminance is applied equally to both eyes; captured images are reference only")
    require(metadata.get("vision", {}).get("mode_semantics") == expected_mode_text,
            "mode semantics differ from the experiment contract")
    require(metadata.get("vision", {}).get("uniform_images_are_reference_only") is (mode == "uniform"),
            "uniform captured-image display flag is inconsistent")
    require(metadata.get("forced_dn_spikes") is False, "trial does not document passive DNs")
    require(metadata.get("odor_input_applied") is (condition != "blank"),
            "odor input flag differs from condition")
    require(metadata.get("robot") == "off", "robot was not marked off")
    require(metadata.get("frozen_manifest_sha256") == _read_manifest().get("manifest_sha256"),
            "frozen candidate manifest hash mismatch")
    require(abs(float(metadata.get("dt_s", -1)) - DT_S) < 1e-12, "not a 10 ms time step")
    require(abs(float(metadata.get("duration_limit_s", -1)) - DURATION_S) < 1e-12, "not a 5 s limit")
    require(metadata.get("forced_dn_spikes") is False, "forced DN spike intervention is not false")
    require(doc.get("status") == "duration_reached", f"early/nonstandard termination: {doc.get('status')}")
    require(result.get("complete") is True and len(frames) == 501, f"expected 501 frames; found {len(frames)}")
    if not frames:
        return {"passed": False, "issues": issues + ["no frames"], "record": str(record_path)}

    expected_source = (None if condition == "blank" else
                       np.asarray(guard.FRUIT, dtype=float) + np.array([0.0, -0.10 if condition == "left" else 0.10, 0.0]))
    source_record = metadata.get("source_xyz_m")
    require((expected_source is None and source_record is None) or
            (expected_source is not None and source_record is not None and
             np.allclose(source_record, expected_source, atol=1e-12, rtol=0)),
            "odor source metadata does not match the radial condition")
    expected_offset = None if condition == "blank" else [0.0, -0.10 if condition == "left" else 0.10, 0.0]
    require(metadata.get("source_offset_m") == expected_offset, "odor source offset metadata differs from the radial condition")
    start_expected = np.asarray(guard.FRUIT, dtype=float) + np.array([0.50, 0.0, 0.0])
    require(np.allclose(metadata.get("start_xyz_m", []), start_expected, atol=1e-12, rtol=0),
            "start pose differs from radial blank-flight geometry")
    require(abs(float(metadata.get("initial_yaw_rad", math.nan)) - math.pi) <= 1e-12,
            "initial heading differs from radial blank-flight geometry")
    require(abs(float(metadata.get("plume_scale_m", math.nan)) - 0.50) <= 1e-12,
            "radial plume scale differs from baseline")
    expected_surfaces = {"left": np.asarray(guard._banana_pts(), dtype=float) + np.array([0.0, -0.10, 0.0]),
                         "right": np.asarray(guard._banana_pts(), dtype=float) + np.array([0.0, 0.10, 0.0])}
    recorded_surfaces = metadata.get("banana_surface_xyz_m", {})
    require(set(recorded_surfaces) == set(SIDES) and all(
        np.allclose(recorded_surfaces.get(side, []), expected_surfaces[side], atol=1e-12, rtol=0) for side in SIDES),
        "both scoring surfaces differ from the radial baseline geometry")

    image_path = ROOT / metadata.get("vision", {}).get("eye_image_npz", "")
    images: dict[str, np.ndarray] = {}
    visual_encoder = None
    column_map_sha256 = None
    try:
        with np.load(image_path) as archive:
            images = {key: archive[key].copy() for key in ("left", "right", "capture_pose_xyz_m", "capture_pose_yaw_rad")}
        require(len(images["left"]) == len(frames) and len(images["right"]) == len(frames),
                "eye image count differs from frame count")
        fly_vision_movie.validate_alignment(frames, images["capture_pose_xyz_m"], images["capture_pose_yaw_rad"])
        canonical_map_path = Path(fly_visual_columns.CACHE).resolve()
        map_path = ROOT / metadata.get("vision", {}).get("column_map_cache", "")
        require(map_path.resolve() == canonical_map_path,
                "trial metadata does not point at fly_visual_columns.CACHE")
        map_path = canonical_map_path
        if not map_path.is_file():
            raise FileNotFoundError(f"missing spatial column map cache: {map_path}")
        column_map_sha256 = fly_visual_columns.sha256(map_path)
        require(column_map_sha256 == metadata.get("vision", {}).get("column_map_sha256"),
                "column map cache SHA-256 differs from trial metadata")
        column_cache = json.loads(map_path.read_text(encoding="utf-8"))
        require(column_cache.get("format_version") == fly_visual_columns.FORMAT_VERSION == 2,
                "spatial receptive field map is not canonical format v2")
        require(Path(column_cache.get("cache_path", "")).resolve() == canonical_map_path,
                "spatial map cache payload does not identify canonical v2 path")
        require("normalized to image aperture with 2 px margin" in column_cache.get("algorithm", {}).get("camera_projection", ""),
                "v2 aperture projection metadata is inconsistent")
        require(column_cache.get("input_sha256") == fly_visual_columns.input_hashes(),
                "column map source inputs have drifted since mapping")
        completeness = ROOT / "reports" / "Drosophila_brain_model-main" / "Completeness_783.csv"
        root_ids = pd.read_csv(completeness, index_col=0).index.astype(str)
        types = pd.read_csv(ROOT / "reports" / "codex783-types.csv.gz", dtype=str).set_index("root_id")["primary_type"].reindex(root_ids).fillna("").to_numpy()
        sides = pd.read_csv(ROOT / "reports" / "codex783-sides.csv.gz", dtype=str).set_index("root_id")["side"].reindex(root_ids).fillna("").to_numpy()
        cell_mask = types == "R1-6"
        visual_encoder = fly_visual_columns.VisualColumnEncoder(root_ids[cell_mask], sides[cell_mask], cache=column_cache)
    except Exception as exc:
        issues.append(f"eye image/column-map audit failed: {type(exc).__name__}: {exc}")

    required_visual = [f"{cell}_{side}" for cell in ("R1-6", "L1", "L2", "DNbe001", "DNge133")
                       for side in SIDES]
    max_luminance_error = 0.0
    max_cell_luminance_mean_error = 0.0
    max_target_drive_mean_error = 0.0
    max_refresh_increment_error = 0.0
    for index, frame in enumerate(frames):
        require(abs(float(frame.get("t_s", math.nan)) - index * DT_S) < 1e-9,
                f"frame {index}: bad timestamp")
        sensor_pose = frames[0] if index == 0 else frames[index - 1]
        expected_sensor = ((0.0, 0.0) if expected_source is None else
                           radial_range.sample_sensor_pair(sensor_pose["xyz_m"], sensor_pose["yaw_rad"], expected_source))
        expected_rates = virtual_gas.encode_sensor_pair(*expected_sensor)
        require(np.allclose(frame.get("sensor_raw_normalized_lr", []), expected_sensor, atol=1e-12, rtol=0),
                f"frame {index}: raw odor sensor does not reconstruct from preceding pose/source")
        require(np.allclose(frame.get("sensor_used_normalized_lr", []), expected_sensor, atol=1e-12, rtol=0),
                f"frame {index}: used odor sensor differs from radial sampler")
        require(np.allclose(frame.get("rates_applied_hz_lr", []), expected_rates, atol=1e-9, rtol=0),
                f"frame {index}: ORN encoder rates do not reconstruct from sensor values")
        for field in ("orn_spikes_left_per_cell", "orn_spikes_right_per_cell"):
            counts = frame.get(field)
            require(isinstance(counts, list) and bool(counts) and
                    all(isinstance(value, (int, float)) and np.isfinite(value) and value >= 0 for value in counts),
                    f"frame {index}: missing/nonfinite measured ORN spike counts {field}")
        if index == 0:
            require(frame.get("retina") is None and frame.get("retina_record_status") == "initial_pose_no_sensory_step",
                    "frame zero must explicitly mark the absence of a sensory step")
            require(frame.get("neural_record_status") == "initial_pose_no_brain_step",
                    "frame zero must explicitly mark the absence of measured neural activity")
            continue
        retinal = frame.get("retina")
        if not isinstance(retinal, dict):
            issues.append(f"frame {index}: missing retina record")
            continue
        spike_fields = retinal.get("mean_spikes_per_cell", {})
        require(all(key in spike_fields and np.isfinite(float(spike_fields[key])) for key in required_visual),
                f"frame {index}: missing/nonfinite measured visual or DN population")
        input_record = retinal.get("input", {})
        require(input_record.get("mode") == mode, f"frame {index}: applied retina mode mismatch")
        if images and visual_encoder is not None:
            expected_cells, diagnostics = visual_encoder.encode(images["left"][index], images["right"][index], mode=mode)
            actual_lr = [float(input_record.get("left_luminance", math.nan)),
                         float(input_record.get("right_luminance", math.nan))]
            whole = diagnostics["whole_frame_luminance"]
            expected_lr = [diagnostics["applied_whole_frame_luminance"][side] for side in SIDES]
            max_luminance_error = max(max_luminance_error, float(np.max(np.abs(np.asarray(actual_lr) - expected_lr))))
            require(np.allclose(actual_lr, expected_lr, atol=1e-7, rtol=0),
                    f"frame {index}: applied luminance does not match saved RGB / mode")
            recorded_whole = input_record.get("whole_frame_luminance", {})
            require(all(abs(float(recorded_whole.get(side, math.nan)) - whole[side]) <= 1e-7 for side in SIDES),
                    f"frame {index}: recorded whole-image luminance differs from RGB")
            side_masks = np.asarray(sides[cell_mask])
            cell_mean = {side: float(np.mean(expected_cells[side_masks == side])) for side in SIDES}
            gap_mv = V_THRESHOLD_MV - V_REST_MV
            drive_cells = (DRIVE_LOW_GAPS + (DRIVE_HIGH_GAPS - DRIVE_LOW_GAPS) * expected_cells) * gap_mv
            drive_mean = {side: float(np.mean(drive_cells[side_masks == side])) for side in SIDES}
            refresh_increment_max = float((1.0 - np.exp(-REFRESH_S / TAU_G_S)) * np.max(drive_cells))
            expected_luma_sha = hashlib.sha256(np.ascontiguousarray(expected_cells, dtype="<f8").tobytes()).hexdigest()
            expected_drive_sha = hashlib.sha256(np.ascontiguousarray(drive_cells, dtype="<f8").tobytes()).hexdigest()
            require(input_record.get("cell_luminance_sha256") == expected_luma_sha,
                    f"frame {index}: per-cell local luminance vector does not reconstruct from RGB/cache")
            require(input_record.get("target_drive_sha256") == expected_drive_sha,
                    f"frame {index}: applied per-cell drive vector does not reconstruct from RGB/cache")
            for side, prefix in (("left", "left"), ("right", "right")):
                cell_error = abs(float(input_record.get(f"{prefix}_cell_luminance_mean", math.nan)) - cell_mean[side])
                max_cell_luminance_mean_error = max(max_cell_luminance_mean_error, cell_error)
                require(cell_error <= 1e-7,
                        f"frame {index}: {side} local visual-column luminance does not reconstruct from RGB")
                drive_error = abs(float(input_record.get(f"{prefix}_target_drive_mean_mV", math.nan)) - drive_mean[side])
                max_target_drive_mean_error = max(max_target_drive_mean_error, drive_error)
                require(drive_error <= 1e-7,
                        f"frame {index}: {side} applied cell drive does not reconstruct from RGB")
                for diagnostic in ("mapped", "tie", "unmapped", "fallback"):
                    key = f"{prefix}_{diagnostic}_count"
                    require(input_record.get(key) == diagnostics[side][f"{diagnostic}_count"],
                            f"frame {index}: column diagnostic count {key} does not match cache")
            refresh_error = abs(float(input_record.get("refresh_increment_max_mV", math.nan)) - refresh_increment_max)
            max_refresh_increment_error = max(max_refresh_increment_error, refresh_error)
            require(refresh_error <= 1e-7, f"frame {index}: substep drive increment differs from reconstructed spatial input")
            require(input_record.get("column_map_sha256") == column_map_sha256,
                    f"frame {index}: retinal input is not bound to the audited column map")
            require(Path(input_record.get("column_map_cache", "")).resolve() == map_path.resolve(),
                    f"frame {index}: retinal input cache path differs from audited map")
            if mode == "uniform":
                grand_mean = (whole["left"] + whole["right"]) / 2.0
                require(np.allclose(expected_cells, grand_mean, atol=1e-12, rtol=0),
                        f"frame {index}: uniform encoder did not provide equal grand-mean drive to every cell")
                require(abs(drive_mean["left"] - drive_mean["right"]) <= 1e-10,
                        f"frame {index}: uniform applied mean drive differs bilaterally")
        for name in metadata.get("frozen_candidate_order", []):
            require(name in frame.get("dn_type_means", {}), f"frame {index}: missing frozen DN {name}")

    decoder_meta = metadata.get("decoder", {})
    decoder = AntennaSteering(tau=float(decoder_meta.get("tau_s", 0.10)),
                              gain=float(decoder_meta.get("gain", 3.5)),
                              limit=float(decoder_meta.get("limit", 1.5)))
    scales = metadata.get("frozen_scales", {})
    max_decoder_error = 0.0
    for index, frame in enumerate(frames):
        if index == 0:
            require(float(frame.get("cmd_yaw_rate_rad_s", math.nan)) == 0.0,
                    "initial pose frame must have zero decoder command")
            continue
        names = metadata.get("frozen_candidate_order", [])
        pool = [sum(float(frame.get("dn_type_means", {}).get(name, [math.nan, math.nan])[side_i]) /
                    float(scales.get(name, 1.0)) for name in names) for side_i in range(2)]
        require(np.allclose(frame.get("pool_LR", []), pool, rtol=0, atol=1e-12),
                f"frame {index}: pooled DN counts do not reconstruct")
        expected_command = 0.0 if index == 0 else float(decoder.step([pool[0]], [pool[1]], 1.0, DT_S))
        max_decoder_error = max(max_decoder_error, abs(float(frame.get("cmd_yaw_rate_rad_s", math.nan)) - expected_command))
    require(max_decoder_error <= 1e-9, "DN decoder commands do not reconstruct")

    surfaces = {side: np.asarray(points, dtype=float) for side, points in metadata.get("banana_surface_xyz_m", {}).items()}
    require(set(surfaces) == set(SIDES), "left/right scoring surfaces are missing")
    minima = {side: math.inf for side in SIDES}
    entries: dict[str, float | None] = {side: None for side in SIDES}
    if set(surfaces) == set(SIDES):
        p0 = np.asarray(frames[0]["xyz_m"], float)
        for side in SIDES:
            gap = float(signed_surface_gap(p0, surfaces[side]))
            minima[side] = gap
            if gap <= THRESHOLD_M:
                entries[side] = 0.0
        n_sub = int(round(DT_S / GAP_DT_S))
        for ix in range(1, len(frames)):
            a = np.asarray(frames[ix - 1]["xyz_m"], float)
            b = np.asarray(frames[ix]["xyz_m"], float)
            for sub in range(1, n_sub + 1):
                point = a + (b - a) * (sub / n_sub)
                time_s = (ix - 1) * DT_S + sub * GAP_DT_S
                for side in SIDES:
                    gap = float(signed_surface_gap(point, surfaces[side]))
                    minima[side] = min(minima[side], gap)
                    if entries[side] is None and gap <= THRESHOLD_M:
                        entries[side] = time_s
        reported_entries = result.get("entry_time_s_by_side", {})
        require(all((reported_entries.get(side) is None and entries[side] is None) or
                    (reported_entries.get(side) is not None and entries[side] is not None and
                     abs(float(reported_entries[side]) - float(entries[side])) <= 1e-9) for side in SIDES),
                "2 cm entry times fail 2 ms reconstruction")
        reported_min = result.get("minimum_gap_m", {})
        require(all(side in reported_min and abs(float(reported_min[side]) - minima[side]) < 1e-9 for side in SIDES),
                "minimum surface gaps fail 2 ms reconstruction")
        first_side = min((side for side in SIDES if entries[side] is not None),
                         key=lambda side: entries[side]) if any(value is not None for value in entries.values()) else None
        first_time = None if first_side is None else entries[first_side]
        require(result.get("first_entry_side") == first_side, "first 2 cm entry side does not reconstruct")
        reported_first = result.get("entry_time_s")
        require((reported_first is None and first_time is None) or
                (reported_first is not None and first_time is not None and abs(float(reported_first) - first_time) <= 1e-9),
                "first 2 cm entry time does not reconstruct")
    audit = {"schema_version": 1, "audit_id": "fly-vision-flight-independent-evidence",
             "trial_id": doc.get("trial_id"), "status": doc.get("status"), "frame_count": len(frames),
             "mode": mode, "condition": condition, "max_rgb_luminance_error": max_luminance_error,
             "column_map_sha256": column_map_sha256,
             "max_cell_luminance_mean_error": max_cell_luminance_mean_error,
             "max_target_drive_mean_error_mV": max_target_drive_mean_error,
             "max_refresh_increment_error_mV": max_refresh_increment_error,
             "odor_input_applied": metadata.get("odor_input_applied"),
             "max_decoder_command_error_rad_s": max_decoder_error, "reconstructed_surface_minima_m": minima,
             "reconstructed_entry_time_s_by_side": entries, "issues": issues, "passed": not issues}
    return audit


def cmd_audit(args: argparse.Namespace) -> int:
    try:
        audit = _audit_trial(args.seed, args.condition, args.mode)
    except Exception as exc:
        print(json.dumps({"passed": False, "error": f"{type(exc).__name__}: {exc}"}, indent=2))
        return 1
    target = OUT / f"{_stem(args.seed, args.condition, args.mode)}-audit.json"
    _atomic_json(target, audit)
    print(json.dumps({"audit": str(target), "passed": audit["passed"], "issues": audit["issues"]}, indent=2))
    return 0 if audit["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("trial", "render", "audit"):
        sub = subs.add_parser(command)
        sub.add_argument("--seed", type=int, choices=SEEDS, required=True)
        sub.add_argument("--condition", choices=CONDITIONS, required=True)
        sub.add_argument("--mode", choices=("vision", "uniform"), required=True)
        sub.set_defaults(func={"trial": cmd_trial, "render": cmd_render, "audit": cmd_audit}[command])
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())





