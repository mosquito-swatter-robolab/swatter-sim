"""Replay recorded seed-227 fly flights with reconstructed banana visibility.

The prepare command renders exact recorded capture poses once. Replay runs each
vision arm in its own connectome instance, sequentially, so peak memory stays
within one brain process.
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

SEED = 227
CONDITIONS = ("left", "right")
SIDES = ("left", "right")
ARMS = ("original_rgb", "moving_background", "static_background")
DT_S = 0.010
STEPS = 500
BIN_STEPS = 10
FLIGHT_OUT = ROOT / "reports" / "fly-vision" / "flight"
OUT = ROOT / "reports" / "fly-banana-replay"
MANIFEST = ROOT / "reports" / "radial-blank" / "screen" / "frozen-selection.json"
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _paths(condition: str) -> tuple[Path, Path, Path]:
    stem = f"s{SEED}-{condition}-vision"
    return (FLIGHT_OUT / f"{stem}.json", FLIGHT_OUT / f"{stem}-eyes.npz",
            OUT / f"s{SEED}-{condition}-prepared-v2.npz")


def _read_source(condition: str) -> tuple[dict[str, Any], dict[str, np.ndarray], Path, Path]:
    record_path, eyes_path, _ = _paths(condition)
    if not record_path.is_file() or not eyes_path.is_file():
        raise FileNotFoundError(f"missing recorded flight artifacts: {record_path} and/or {eyes_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    with np.load(eyes_path, allow_pickle=False) as archive:
        eyes = {name: np.asarray(archive[name]) for name in archive.files}
    frames = record.get("frames", [])
    if record.get("seed") != SEED or record.get("condition") != condition or record.get("mode") != "vision":
        raise ValueError(f"unexpected source identity in {record_path}")
    if record.get("status") != "duration_reached" or len(frames) != STEPS + 1:
        raise ValueError(f"source flight must contain {STEPS + 1} completed frames: {record_path}")
    if not all(name in eyes for name in ("left", "right", "capture_pose_xyz_m", "capture_pose_yaw_rad", "t_s")):
        raise ValueError(f"source eye NPZ lacks required arrays: {eyes_path}")
    if any(len(eyes[name]) != STEPS + 1 for name in eyes):
        raise ValueError(f"source eye NPZ arrays are not exactly {STEPS + 1} frames: {eyes_path}")
    return record, eyes, record_path, eyes_path


def _set_replay_pose(fly: Any, xyz: np.ndarray, yaw: float, qpos: np.ndarray) -> None:
    """Set physical eye extrinsics from a recorded renderer qpos and pose."""
    import mujoco

    renderer_model = fly.renderer_model
    source_model = fly._model
    if qpos.size != renderer_model.nq:
        raise ValueError(f"recorded qpos length {qpos.size} != renderer model nq {renderer_model.nq}")
    fly.renderer_data.qpos[:] = qpos
    mujoco.mj_forward(renderer_model, fly.renderer_data)

    # Copy the recorded articulated pose to the live Flybody model by joint name.
    # The free root is placed from the recorded metric pose, matching _sync_renderer.
    source_names = {}
    for joint in range(source_model.njnt):
        name = mujoco.mj_id2name(source_model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if name:
            source_names[name.removeprefix("walker/")] = joint
    sizes = {int(mujoco.mjtJoint.mjJNT_BALL): 4,
             int(mujoco.mjtJoint.mjJNT_FREE): 7}
    renderer_free = None
    source_free = None
    for joint in range(renderer_model.njnt):
        if renderer_model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
            renderer_free = joint
            break
    for joint in range(source_model.njnt):
        if source_model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
            source_free = joint
            break
    for rj in range(renderer_model.njnt):
        name = mujoco.mj_id2name(renderer_model, mujoco.mjtObj.mjOBJ_JOINT, rj)
        sj = source_names.get(name) if name else None
        if sj is None or renderer_model.jnt_type[rj] != source_model.jnt_type[sj]:
            continue
        joint_type = int(renderer_model.jnt_type[rj])
        if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        size = sizes.get(joint_type, 1)
        ra, sa = int(renderer_model.jnt_qposadr[rj]), int(source_model.jnt_qposadr[sj])
        fly._data.qpos[sa:sa + size] = qpos[ra:ra + size]
    if renderer_free is None or source_free is None:
        raise ValueError("recorded flight/source model does not contain a free root joint")
    radr = int(renderer_model.jnt_qposadr[renderer_free])
    sadr = int(source_model.jnt_qposadr[source_free])
    fly._data.qpos[sadr:sadr + 3] = np.asarray(xyz, dtype=float) * 100.0
    fly._data.qpos[sadr + 3:sadr + 7] = qpos[radr + 3:radr + 7]
    mujoco.mj_forward(source_model, fly._data)
    # ``Fly.pos`` adds its externally supplied start offset to displacement from
    # the environment's initial pose. Preserve that convention while forcing the
    # rendered camera center to the absolute recorded scene coordinate.
    fly._p = fly._p0 + (np.asarray(xyz, dtype=float) - fly._start) * 100.0
    fly._quat = np.asarray(qpos[radr + 3:radr + 7], dtype=float).copy()
    fly._dyaw = float(yaw) - fly._heading
    fly._yaw_prev = math.atan2(2.0 * (fly._quat[0] * fly._quat[3] + fly._quat[1] * fly._quat[2]),
                               1.0 - 2.0 * (fly._quat[2] ** 2 + fly._quat[3] ** 2))


def _prepare_one(condition: str) -> Path:
    record, eyes, record_path, eyes_path = _read_source(condition)
    _, _, target = _paths(condition)
    source_hashes = {"record_json_sha256": _sha_file(record_path), "eye_npz_sha256": _sha_file(eyes_path)}
    if target.is_file():
        with np.load(target, allow_pickle=False) as cached:
            metadata = json.loads(str(cached["metadata_json"].item()))
        if metadata.get("source_hashes") != source_hashes:
            raise ValueError(f"prepared cache belongs to different source files: {target}")
        print(f"reusing {target}")
        return target

    import banana_guard
    import flybody_wing
    from fly_eyes import EyeScene

    start = np.asarray(banana_guard.FRUIT, dtype=float) + np.array([0.50, 0.0, 0.0])
    fly = flybody_wing.Fly(str(ROOT), start, math.pi)
    scene = EyeScene(fly)
    frame_records = record["frames"]
    n = STEPS + 1
    arrays: dict[str, np.ndarray] = {
        "original_rgb_left": np.asarray(eyes["left"], dtype=np.uint8),
        "original_rgb_right": np.asarray(eyes["right"], dtype=np.uint8),
        "capture_pose_xyz_m": np.asarray(eyes["capture_pose_xyz_m"], dtype=np.float64),
        "capture_pose_yaw_rad": np.asarray(eyes["capture_pose_yaw_rad"], dtype=np.float64),
        "t_s": np.asarray(eyes["t_s"], dtype=np.float64),
    }
    for side in SIDES:
        arrays[f"moving_background_rgb_{side}"] = np.empty_like(arrays[f"original_rgb_{side}"])
        arrays[f"none_visible_rgb_{side}"] = np.empty_like(arrays[f"original_rgb_{side}"])
        arrays[f"banana_mask_{side}"] = np.empty(arrays[f"original_rgb_{side}"].shape[:3], dtype=bool)
    both_exact = True
    both_mismatch = None
    both_max_abs_rgb = 0
    both_different_pixels = 0
    per_frame_reference_delta = []
    none_constant = True
    first_background = None
    max_pose_position_error_m = 0.0
    max_pose_yaw_error_rad = 0.0
    max_qpos_error = 0.0
    try:
        for image_index in range(n):
            flight_index = max(0, image_index - 1)
            frame = frame_records[flight_index]
            xyz = np.asarray(eyes["capture_pose_xyz_m"][image_index], dtype=float)
            yaw = float(eyes["capture_pose_yaw_rad"][image_index])
            # NPZ indices 0 and 1 are both at source frame 0. Render from that
            # exact captured raw renderer state, without round-tripping through
            # Flybody's differently ordered physics qpos.
            qpos = np.asarray(frame["fly_qpos"], dtype=float)
            _set_replay_pose(fly, xyz, yaw, qpos)
            actual_xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
            actual_yaw = float(fly.yaw())
            xyz_error = float(np.max(np.abs(actual_xyz - xyz)))
            yaw_error = abs(actual_yaw - yaw)
            qpos_error = float(np.max(np.abs(np.asarray(fly.data.qpos, dtype=float) - qpos)))
            max_pose_position_error_m = max(max_pose_position_error_m, xyz_error)
            max_pose_yaw_error_rad = max(max_pose_yaw_error_rad, yaw_error)
            max_qpos_error = max(max_qpos_error, qpos_error)
            if xyz_error > 1e-9 or yaw_error > 1e-9 or qpos_error > 1e-7:
                raise RuntimeError(f"reconstructed capture pose differs at image {image_index}: "
                                   f"xyz={xyz_error:.3g} m, yaw={yaw_error:.3g} rad, qpos={qpos_error:.3g}")
            if xyz_error > 1e-9 or yaw_error > 1e-9:
                raise RuntimeError(f"Flybody wrapper pose differs from archived capture pose at image {image_index}")
            both = scene.capture(fly, visible="both")
            none = scene.capture(fly, visible="none")
            archived = (arrays["original_rgb_left"][image_index], arrays["original_rgb_right"][image_index])
            frame_delta = {"image_index": image_index, "by_eye": {}}
            for side_index, side in enumerate(SIDES):
                rendered = np.asarray(both[side_index], dtype=np.uint8)
                if not np.array_equal(rendered, archived[side_index]):
                    both_exact = False
                difference = np.abs(rendered.astype(np.int16) - archived[side_index].astype(np.int16))
                changed_pixels = np.any(difference != 0, axis=2)
                max_delta = int(difference.max())
                pixel_delta = int(np.count_nonzero(changed_pixels))
                both_max_abs_rgb = max(both_max_abs_rgb, max_delta)
                both_different_pixels += pixel_delta
                frame_delta["by_eye"][side] = {"max_abs_rgb": max_delta, "different_pixels": pixel_delta}
                if (max_delta or pixel_delta) and both_mismatch is None:
                    both_mismatch = {"image_index": image_index, "side": side,
                                     "max_abs_rgb": max_delta,
                                     "different_pixels": pixel_delta,
                                     "different_channel_values": int(np.count_nonzero(difference)),
                                     "mean_abs_rgb": float(np.mean(difference)),
                                     "recorded_pose_xyz_m": xyz.tolist(),
                                     "renderer_wrapper_pose_xyz_m": fly.pos().tolist(),
                                     "recorded_yaw_rad": yaw, "renderer_wrapper_yaw_rad": fly.yaw()}
                background = np.asarray(none[side_index], dtype=np.uint8)
                arrays[f"none_visible_rgb_{side}"][image_index] = background
                fruit_mask = np.any(rendered != background, axis=2)
                composite = archived[side_index].copy()
                composite[fruit_mask] = background[fruit_mask]
                if not np.array_equal(composite[~fruit_mask], archived[side_index][~fruit_mask]):
                    raise RuntimeError(f"non-fruit background pixels changed at image {image_index}/{side}")
                arrays[f"moving_background_rgb_{side}"][image_index] = composite
                arrays[f"banana_mask_{side}"][image_index] = fruit_mask
            per_frame_reference_delta.append(frame_delta)
            if first_background is None:
                first_background = tuple(np.asarray(img, dtype=np.uint8).copy() for img in none)
            none_constant = none_constant and all(np.array_equal(np.asarray(none[i], dtype=np.uint8), first_background[i])
                                                   for i in range(2))
            if image_index % 50 == 0:
                print(f"{condition}: prepared pose {image_index}/{n - 1}")
    finally:
        scene.close()
        close = getattr(fly.env, "close", None)
        if callable(close):
            close()
        gc.collect()

    if both_max_abs_rgb > 1:
        raise RuntimeError(f"re-rendered reference differs by more than one RGB level for {condition}: "
                           f"max={both_max_abs_rgb}, first={both_mismatch}; refusing cache")
    metadata = {"schema_version": 1, "seed": SEED, "condition": condition,
                "steps": STEPS, "dt_s": DT_S, "source_hashes": source_hashes,
                "alignment": "image 0 uses flight frame 0; image k (1..500) is rendered at exact qpos from flight frame k-1 and fed to brain step k",
                "both_visible_byte_identical_to_archived_rgb": both_exact,
                "both_visible_max_abs_rgb_error": both_max_abs_rgb,
                "both_visible_different_pixels_total_both_eyes_all_frames": both_different_pixels,
                "both_visible_reference_delta_by_frame": per_frame_reference_delta,
                "reference_pixel_tolerance_rgb_levels": 1,
                "moving_background_composite": "archived RGB copied exactly outside the per-pose pixel mask where same-pose both-visible and none-visible renders differ; only those pixels replaced with none-visible background",
                "none_visible_only_background": True,
                "pose_reconstruction": "Set the raw renderer model to frames[max(0,image_index-1)].fly_qpos; use the matching archived capture xyz/yaw with EyeScene camera synchronization; image 0 and 1 both use frame 0",
                "max_pose_position_error_m": max_pose_position_error_m,
                "max_pose_yaw_error_rad": max_pose_yaw_error_rad,
                "max_renderer_qpos_abs_error": max_qpos_error}
    metadata["none_visible_is_static_background"] = none_constant
    metadata["moving_background_arm_semantics"] = "both banana targets hidden; none-visible scenery rendered at each exact recorded capture pose"
    # The replay's static-background control intentionally uses the first none-visible image.
    for side_index, side in enumerate(SIDES):
        arrays[f"static_background_rgb_{side}"] = np.repeat(first_background[side_index][None, ...], n, axis=0)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays, metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)))
    tmp.replace(target)
    print(f"prepared {target}; both_visible_byte_identical={both_exact}; none_visible_constant={none_constant}")
    return target


def _frozen_selection() -> dict[str, Any]:
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"missing frozen DN selection: {MANIFEST}")
    frozen = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = hashlib.sha256(json.dumps({k: v for k, v in frozen.items() if k != "manifest_sha256"},
                                         sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if frozen.get("status") != "frozen" or frozen.get("manifest_sha256") != expected:
        raise ValueError("frozen candidate manifest is absent, unfrozen, or has a SHA-256 mismatch")
    return frozen


def _run_arm(condition: str, arm: str, images: tuple[np.ndarray, np.ndarray],
             source: dict[str, Any], frozen: dict[str, Any]) -> dict[str, Any]:
    import dn_reversal
    import banana_guard
    import flybody_wing
    import flywire783
    from antenna_steering import AntennaSteering
    from fly_eyes import EyeScene
    from fly_retina import Retina

    np.random.seed(SEED)
    brain = flywire783.Brain(str(ROOT), SEED, orn_types=ORN_TYPES)
    start = np.asarray(banana_guard.FRUIT, dtype=float) + np.array([0.50, 0.0, 0.0])
    fly = flybody_wing.Fly(str(ROOT), start, math.pi)
    decoder = AntennaSteering()
    eyes = EyeScene(fly)
    retina = Retina(brain)
    orn_l = np.concatenate([brain.type_indices[name][brain.sides[brain.type_indices[name]] == "left"]
                            for name in ORN_TYPES])
    orn_r = np.concatenate([brain.type_indices[name][brain.sides[brain.type_indices[name]] == "right"]
                            for name in ORN_TYPES])
    ids, _types, _sides, _classes = dn_reversal._metadata()
    id_to_ix = {root_id: index for index, root_id in enumerate(ids)}
    selected: dict[str, dict[str, np.ndarray]] = {}
    for name in frozen["selected_types"]:
        selected[name] = {}
        for side in SIDES:
            roots = frozen["selected_ids"][name][side]
            missing = [root for root in roots if root not in id_to_ix]
            if missing:
                raise ValueError(f"selected DN IDs missing from connectome: {name}/{side}/{missing}")
            selected[name][side] = np.asarray([id_to_ix[root] for root in roots], dtype=int)
    original_frames = source["frames"]
    traces = []
    try:
        for step in range(1, STEPS + 1):
            rates = original_frames[step]["rates_applied_hz_lr"]
            retina.apply((images[0][step], images[1][step]), dt=DT_S, mode="vision")
            before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
            brain.step(float(rates[0]), float(rates[1]), ms=10, read_orn=True)
            delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
            observed_orn_left = [int(delta[index]) for index in orn_l]
            observed_orn_right = [int(delta[index]) for index in orn_r]
            expected_orn_left = original_frames[step]["orn_spikes_left_per_cell"]
            expected_orn_right = original_frames[step]["orn_spikes_right_per_cell"]
            orn_matches_source = observed_orn_left == expected_orn_left and observed_orn_right == expected_orn_right
            if arm == "original_rgb" and not orn_matches_source:
                side = "left" if observed_orn_left != expected_orn_left else "right"
                observed = observed_orn_left if side == "left" else observed_orn_right
                expected = expected_orn_left if side == "left" else expected_orn_right
                first_diff = next((i for i, (a, b) in enumerate(zip(observed, expected)) if a != b), None)
                raise RuntimeError(f"{condition}/{arm}: recorded per-cell ORN spikes diverge at step {step} "
                                   f"({side}, first cell {first_diff}); replay seed/order/input must match source")
            means: dict[str, list[float]] = {}
            counts: dict[str, list[int]] = {}
            pool = [0.0, 0.0]
            for name in frozen["selected_types"]:
                counts[name] = [int(delta[selected[name][side]].sum()) for side in SIDES]
                means[name] = [counts[name][i] / len(selected[name][side]) for i, side in enumerate(SIDES)]
                scale = float(frozen.get("scales", {}).get(name, 1.0))
                pool[0] += means[name][0] / scale
                pool[1] += means[name][1] / scale
            command = float(decoder.step([pool[0]], [pool[1]], 1.0, DT_S))
            if arm == "original_rgb" and step in (1, 5):
                mean_errors = [abs(means[name][side_i] - float(original_frames[step]["dn_type_means"][name][side_i]))
                               for name in frozen["selected_types"] for side_i in range(2)]
                command_error = abs(command - float(original_frames[step]["cmd_yaw_rate_rad_s"]))
                if any(error > 1e-12 for error in mean_errors) or command_error > 1e-12:
                    raise RuntimeError(f"original replay diverges at step {step}: max DN mean error="
                                       f"{max(mean_errors, default=0.0):.6g}, command error={command_error:.6g}")
            traces.append({"step": step, "t_s": step * DT_S,
                           "orn_spikes_left_per_cell": observed_orn_left,
                           "orn_spikes_right_per_cell": observed_orn_right,
                           "orn_output_matches_source": orn_matches_source,
                           "orn_different_cells_left": sum(a != b for a, b in zip(observed_orn_left, expected_orn_left)),
                           "orn_different_cells_right": sum(a != b for a, b in zip(observed_orn_right, expected_orn_right)),
                           "dn_type_spikes": counts, "dn_type_mean_spikes_per_cell": means,
                           "cmd_yaw_rate_rad_s": command,
                           "original_dn_type_means": original_frames[step]["dn_type_means"],
                           "original_cmd_yaw_rate_rad_s": float(original_frames[step]["cmd_yaw_rate_rad_s"])})
            if step % 100 == 0:
                print(f"{condition}/{arm}: replayed {step}/{STEPS}")
    finally:
        # Brian2 objects are process-global; dropping all references before the next arm
        # lets the allocator reclaim the one connectome instance.
        eyes.close()
        close = getattr(fly.env, "close", None)
        if callable(close):
            close()
        del retina, brain, fly, eyes
        gc.collect()
    return {"steps": traces}


def _summarize_bins(traces: list[dict[str, Any]], selected_types: list[str]) -> list[dict[str, Any]]:
    bins = []
    for start in range(0, len(traces), BIN_STEPS):
        rows = traces[start:start + BIN_STEPS]
        types: dict[str, Any] = {}
        for name in selected_types:
            types[name] = {
                "spikes_lr": [sum(row["dn_type_spikes"][name][i] for row in rows) for i in range(2)],
                "mean_spikes_per_cell_lr": [float(np.mean([row["dn_type_mean_spikes_per_cell"][name][i] for row in rows])) for i in range(2)],
                "original_mean_spikes_per_cell_lr": [float(np.mean([row["original_dn_type_means"][name][i] for row in rows])) for i in range(2)],
            }
        bins.append({"start_t_s": start * DT_S, "end_t_s": (start + len(rows)) * DT_S,
                     "steps": len(rows), "dn_types": types,
                     "orn_spike_count_lr": [sum(sum(row[key]) for row in rows)
                                             for key in ("orn_spikes_left_per_cell", "orn_spikes_right_per_cell")],
                     "orn_different_cells_lr": [sum(row[key] for row in rows)
                                                for key in ("orn_different_cells_left", "orn_different_cells_right")],
                     "command_mean_rad_s": float(np.mean([row["cmd_yaw_rate_rad_s"] for row in rows])),
                     "original_command_mean_rad_s": float(np.mean([row["original_cmd_yaw_rate_rad_s"] for row in rows]))})
    return bins


def _replay_one(condition: str) -> Path:
    record, _, _, _ = _read_source(condition)
    _, _, cache_path = _paths(condition)
    target = OUT / f"s{SEED}-{condition}-replay.json"
    if not cache_path.is_file():
        raise FileNotFoundError(f"run prepare first: {cache_path}")
    frozen = _frozen_selection()
    expected_source_sha = _sha_file(_paths(condition)[0])
    if target.exists():
        output = json.loads(target.read_text(encoding="utf-8"))
        if output.get("metadata", {}).get("source_record_sha256") != expected_source_sha:
            raise ValueError(f"checkpoint belongs to different source record: {target}")
        if output.get("status") == "complete":
            raise FileExistsError(f"replay already complete; refusing overwrite: {target}")
    else:
        output = {"schema_version": 1, "experiment_id": "fly-banana-visibility-replay",
                  "status": "running", "seed": SEED, "condition": condition,
                  "dt_s": DT_S, "steps": STEPS,
                  "common_input": "each arm uses the exact recorded rates_applied_hz_lr for its matching original flight frame; same seed, connectome, retinal column map, frozen selected DN IDs/scales, and AntennaSteering parameters",
                  "arms": {},
                  "metadata": {"source_trial": f"s{SEED}-{condition}-vision",
                               "source_record_sha256": expected_source_sha,
                               "prepared_npz": str(cache_path.relative_to(ROOT)).replace("\\", "/"),
                               "frozen_candidate_order": frozen["selected_types"],
                               "frozen_candidate_ids": frozen["selected_ids"],
                               "frozen_scales": frozen.get("scales", {}),
                               "decoder": {"class": "AntennaSteering", "tau_s": 0.10, "gain": 3.5, "limit": 1.5},
                               "time_bin_s": BIN_STEPS * DT_S,
                               "binning": "bins 10 brain steps; DN spikes are sums per selected population, means are the arithmetic mean of per-step population spike means"}}
    with np.load(cache_path, allow_pickle=False) as cache:
        prep_meta = json.loads(str(cache["metadata_json"].item()))
        current_record, current_eyes, _ = _paths(condition)
        expected_prepared_hashes = {"record_json_sha256": _sha_file(current_record),
                                    "eye_npz_sha256": _sha_file(current_eyes)}
        if prep_meta.get("source_hashes") != expected_prepared_hashes:
            raise ValueError(f"prepared cache source hashes do not match current source files: {cache_path}")
        output["metadata"]["prepared_metadata"] = prep_meta
        if (prep_meta.get("both_visible_max_abs_rgb_error", math.inf) > 1 or
                prep_meta.get("none_visible_only_background") is not True):
            raise ValueError(f"prepared cache exceeds the documented RGB tolerance or lacks none-visible provenance: {cache_path}")
        variants = {
            "original_rgb": (cache["original_rgb_left"], cache["original_rgb_right"]),
            "moving_background": (cache["moving_background_rgb_left"], cache["moving_background_rgb_right"]),
            "static_background": (cache["static_background_rgb_left"], cache["static_background_rgb_right"]),
        }
        selected_arms = [args_arm for args_arm in ARMS if args_arm in _requested_arms]
        for arm in selected_arms:
            if arm in output["arms"]:
                print(f"{condition}/{arm}: checkpoint already exists; skipping")
                continue
            print(f"{condition}/{arm}: starting replay")
            result = _run_arm(condition, arm, variants[arm], record, frozen)
            traces = result["steps"]
            dn_errors = [abs(float(row["dn_type_mean_spikes_per_cell"][name][side_i]) -
                             float(row["original_dn_type_means"][name][side_i]))
                         for row in traces for name in frozen["selected_types"] for side_i in range(2)]
            cmd_errors = [abs(row["cmd_yaw_rate_rad_s"] - row["original_cmd_yaw_rate_rad_s"]) for row in traces]
            fidelity = {"max_abs_dn_mean_error_spikes_per_cell_step": max(dn_errors, default=0.0),
                         "mean_abs_dn_mean_error_spikes_per_cell_step": float(np.mean(dn_errors)) if dn_errors else 0.0,
                         "max_abs_command_error_rad_s": max(cmd_errors, default=0.0),
                         "mean_abs_command_error_rad_s": float(np.mean(cmd_errors)) if cmd_errors else 0.0,
                         "exact_dn_means_and_commands": all(value == 0.0 for value in (*dn_errors, *cmd_errors)),
                         "orn_output_mismatch_steps": sum(not row["orn_output_matches_source"] for row in traces),
                         "orn_different_cells_left_total": sum(row["orn_different_cells_left"] for row in traces),
                         "orn_different_cells_right_total": sum(row["orn_different_cells_right"] for row in traces)}
            result["time_bins"] = _summarize_bins(result["steps"], frozen["selected_types"])
            result["fidelity_vs_original_flight"] = fidelity
            output["arms"][arm] = result
            _atomic_json(target, output)
            print(f"{condition}/{arm}: checkpoint saved ({len(output['arms'][arm]['steps'])} steps)")
    if set(output["arms"]) == set(ARMS):
        output["status"] = "complete"
    _atomic_json(target, output)
    print(f"replayed {target}")
    for arm, arm_result in output["arms"].items():
        stats = arm_result["fidelity_vs_original_flight"]
        print(f"{arm}: max DN mean error={stats['max_abs_dn_mean_error_spikes_per_cell_step']:.6g}, "
              f"max command error={stats['max_abs_command_error_rad_s']:.6g}")
    return target


_requested_arms = ARMS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "replay"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--condition", choices=(*CONDITIONS, "all"), default="all")
        if name == "replay":
            sub.add_argument("--arm", choices=ARMS, action="append", dest="arms",
                             help="run only this arm; repeat to select several (default: all) ")
    args = parser.parse_args(argv)
    global _requested_arms
    if args.command == "replay":
        _requested_arms = tuple(args.arms) if args.arms else ARMS
    conditions = CONDITIONS if args.condition == "all" else (args.condition,)
    for condition in conditions:
        if args.command == "prepare":
            _prepare_one(condition)
        else:
            _replay_one(condition)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
