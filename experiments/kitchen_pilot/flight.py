"""Run one kitchen pilot flight with native Flybody, FlyWire retina, and frozen DNs."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import (
    CONDITIONS,
    DT_S,
    DURATION_S,
    EXPERIMENT_ID,
    FROZEN_TYPES,
    GAP_DT_S,
    ORN_TYPES,
    OUT,
    ROOT,
    SOLID_M,
    THRESHOLD_M,
    stem,
    trial_paths,
)
from .scene import (
    banana_surfaces,
    carousel_centers,
    gaps_at,
    scene_payload,
    start_pose,
)

FROZEN_MANIFEST = ROOT / "reports" / "radial-blank" / "screen" / "frozen-selection.json"
SPEED_M_S = 0.14
RATE_MAX_HZ = 180.0
SIDES = ("left", "right")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha_json(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_frozen() -> dict:
    if not FROZEN_MANIFEST.is_file():
        raise ValueError(f"missing frozen DN manifest: {FROZEN_MANIFEST}")
    frozen = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))
    if frozen.get("status") != "frozen":
        raise ValueError("frozen DN manifest is not frozen")
    expected = _sha_json({key: value for key, value in frozen.items() if key != "manifest_sha256"})
    if not frozen.get("manifest_sha256") or frozen["manifest_sha256"] != expected:
        raise ValueError("frozen DN manifest SHA-256 mismatch")
    if tuple(frozen.get("selected_types", ())) != FROZEN_TYPES:
        raise ValueError(f"frozen DN manifest must select {FROZEN_TYPES}")
    for name in FROZEN_TYPES:
        if not frozen.get("selected_ids", {}).get(name):
            raise ValueError(f"frozen DN manifest lacks IDs for {name}")
    return frozen


def _close_fly(fly) -> None:
    owner = getattr(fly, "env", getattr(fly, "_env", None))
    close = getattr(owner, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _dn_indices(frozen: dict) -> dict[str, dict[str, np.ndarray]]:
    import dn_reversal

    ids, _types, _sides, _classes = dn_reversal._metadata()
    id_to_index = {root_id: index for index, root_id in enumerate(ids)}
    indices: dict[str, dict[str, np.ndarray]] = {}
    for name in FROZEN_TYPES:
        indices[name] = {}
        for side in SIDES:
            cell_ids = list(frozen["selected_ids"][name][side])
            missing = [root_id for root_id in cell_ids if root_id not in id_to_index]
            if missing:
                raise ValueError(f"frozen DN IDs missing from connectome: {name}/{side}: {missing}")
            ix = np.asarray([id_to_index[root_id] for root_id in cell_ids], dtype=int)
            if not len(ix):
                raise ValueError(f"empty frozen DN population: {name}/{side}")
            indices[name][side] = ix
    return indices


def _odor_rates(xyz, yaw, condition: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the encoder rates and five-source mean raw sensor pair."""
    from radial_range import sample_sensor_pair
    from virtual_gas import encode_sensor_pair

    sources = carousel_centers()
    by_source = (np.zeros((len(sources), 2), dtype=float) if condition == "blank" else
                 np.asarray([sample_sensor_pair(xyz, yaw, source) for source in sources], dtype=float))
    raw = np.mean(by_source, axis=0)
    # Preserve the legacy bounded concentration scale: average raw field samples
    # before encoding; never add encoded source rates.
    rates = np.asarray(encode_sensor_pair(float(raw[0]), float(raw[1])), dtype=float)
    return rates, raw, by_source


def _clean_outputs(paths: dict[str, Path], force: bool) -> None:
    existing = [path for path in paths.values() if path.exists()]
    if existing and not force:
        raise FileExistsError(
            "refusing to overwrite existing kitchen pilot outputs: "
            + ", ".join(str(path) for path in existing)
        )
    if force:
        for path in existing:
            path.unlink()


def run_trial(seed: int = 227, condition: str = "odor", out_dir: Path = OUT,
              duration: float = DURATION_S, force: bool = False) -> dict:
    """Execute one 6 s kitchen trial and preserve JSON, eyes, and log."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be a positive finite number")
    out_dir = Path(out_dir)
    paths = trial_paths(out_dir, seed, condition)
    _clean_outputs(paths, force)
    out_dir.mkdir(parents=True, exist_ok=True)

    import banana_connectome as connectome
    import flybody_wing
    import flywire783
    from antenna_steering import AntennaSteering
    from fly_retina import Retina

    from .eyes import KitchenEyeScene

    frozen = read_frozen()
    np.random.seed(int(seed))
    start, heading = start_pose()
    surfaces = banana_surfaces()
    centers = carousel_centers()

    brain = flywire783.Brain(str(ROOT), int(seed), orn_types=ORN_TYPES)
    fly = flybody_wing.Fly(str(ROOT), start, heading)
    decoder = AntennaSteering()
    eyes = KitchenEyeScene(fly)
    retina = Retina(brain)
    dn_indices = _dn_indices(frozen)

    orn_l = np.concatenate([
        brain.type_indices[name][brain.sides[brain.type_indices[name]] == "left"]
        for name in ORN_TYPES
    ])
    orn_r = np.concatenate([
        brain.type_indices[name][brain.sides[brain.type_indices[name]] == "right"]
        for name in ORN_TYPES
    ])
    if not len(orn_l) or not len(orn_r):
        raise ValueError("expected bilateral measured ORN populations")

    xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
    yaw = float(fly.yaw())
    initial_gaps = gaps_at(xyz)
    minima = list(initial_gaps)
    entries: list[float | None] = [0.0 if gap <= THRESHOLD_M else None for gap in initial_gaps]
    solid = next(((index, 0.0, gap) for index, gap in enumerate(initial_gaps) if gap <= SOLID_M), None)
    trace_t: list[float] = [0.0]
    trace_gaps: list[list[float]] = [list(initial_gaps)]
    frames: list[dict] = []
    eye_left: list[np.ndarray] = []
    eye_right: list[np.ndarray] = []
    eye_pose_xyz: list[np.ndarray] = []
    eye_pose_yaw: list[float] = []
    expected_frames = int(round(float(duration) / DT_S)) + 1
    total_steps = expected_frames - 1
    status = "running"
    solid_event: dict | None = None

    log_lines: list[str] = [
        f"experiment={EXPERIMENT_ID} seed={seed} condition={condition} duration_s={duration:.3f}",
        f"start_xyz_m={_fmt(xyz)} heading_rad={yaw:.9g}",
        f"carousel_centers_xyz_m={json.dumps(centers.tolist(), separators=(',', ':'))}",
        f"frozen_manifest={FROZEN_MANIFEST.relative_to(ROOT).as_posix()} "
        f"sha256={frozen['manifest_sha256']} types={list(FROZEN_TYPES)}",
        "robot=off arm=none forced_dn_spikes=false external_target_steering=false",
        "odor_input=" + ("five radial sources; per-antenna mean of raw dimensionless concentrations; one legacy encoder call" if condition == "odor" else "blank raw 0/0; legacy encoder baseline rates"),
    ]

    def save_log(final: str | None = None) -> None:
        text = "\n".join(log_lines) + "\n"
        if final:
            text += final + "\n"
        paths["log"].write_text(text, encoding="utf-8")

    def payload(final_status: str) -> dict:
        entry_times = entries
        entered = [value for value in entry_times if value is not None]
        first_entry = min(entered) if entered else None
        first_index = None
        if first_entry is not None:
            first_index = next(index for index, value in enumerate(entry_times)
                               if value is not None and abs(value - first_entry) <= 1e-12)
        first_center = None if first_index is None else centers[first_index].tolist()
        closest_index = int(np.argmin(minima))
        if solid_event is not None:
            outcome = "solid_crossing"
        elif condition == "blank":
            outcome = "blank_no_entry" if first_entry is None else "blank_surface_entry"
        else:
            outcome = "odor_no_entry" if first_entry is None else "odor_surface_entry"
        return {
            "schema_version": 1,
            "experiment_id": EXPERIMENT_ID,
            "trial_id": stem(seed, condition),
            "seed": int(seed),
            "condition": condition,
            "status": final_status,
            "metadata": {
                "created_at_utc": _now(),
                "dt_s": DT_S,
                "duration_limit_s": float(duration),
                "duration_is_standard_6s": bool(abs(float(duration) - DURATION_S) <= 1e-12),
                "interpolation_dt_s": GAP_DT_S,
                "threshold_m": THRESHOLD_M,
                "solid_threshold_m": SOLID_M,
                "start_xyz_m": start.tolist(),
                "initial_yaw_rad": heading,
                "speed_m_s": SPEED_M_S,
                "speed_policy": "constant forward speed; no odor gate; only the frozen DN yaw command steers",
                "odor": {
                    "applied": condition == "odor",
                    "sources_xyz_m": centers.tolist() if condition == "odor" else [],
                    "source_count": 5 if condition == "odor" else 0,
                    "sensor_model": ("radial_range.sample_sensor_pair at each of five fixed source centers; arithmetic mean of raw dimensionless concentrations per antenna"
                                     if condition == "odor" else "blank input; each per-source raw concentration is 0 and the raw antenna mean is 0/0"),
                    "sensor_scale_m": 0.50,
                    "encoder": "virtual_gas.encode_sensor_pair called once after averaging raw concentrations",
                    "blank_definition": "no odor source; raw concentrations are exactly 0/0 and legacy encoder rates are the baseline",
                },
                "vision": {
                    "renderer": "kitchen_pilot.eyes.KitchenEyeScene",
                    "retina": "fly_retina.Retina",
                    "mode": "vision",
                    "mode_semantics": "per-eye captured RGB is sampled through the existing v2 Voronoi local luminance receptive fields",
                    "eye_image_npz": paths["eyes"].relative_to(ROOT).as_posix(),
                    "image_capture_alignment": "each eye image is rendered at the pose immediately before its brain step",
                },
                "brain": "FlyWire 783 (flywire783.Brain)",
                "body": "native MuJoCo Flybody flight policy (flybody_wing.Fly)",
                "robot": "off",
                "arm": "none",
                "external_target_steering": False,
                "target_steering": False,
                "forced_dn_spikes": False,
                "frozen_candidate_order": list(FROZEN_TYPES),
                "frozen_candidate_ids": frozen["selected_ids"],
                "frozen_scales": frozen.get("scales", {name: 1.0 for name in FROZEN_TYPES}),
                "frozen_manifest_path": FROZEN_MANIFEST.relative_to(ROOT).as_posix(),
                "frozen_manifest_sha256": frozen["manifest_sha256"],
                "decoder": {
                    "class": "AntennaSteering",
                    "tau_s": decoder.tau,
                    "gain": decoder.gain,
                    "limit": decoder.limit,
                    "gate": 1.0,
                    "input": "sum of frozen DN type means divided by frozen scales; no target direction or target label is read",
                },
                "scene": scene_payload(),
                "scoring": {
                    "surface_definition": "centerline distance minus banana radius 8.5 mm minus fly radius 1.5 mm",
                    "threshold_m": THRESHOLD_M,
                    "interpolation_dt_s": GAP_DT_S,
                    "solid_crossing_rule": "first 2 ms sample with signed surface gap <= 0 m stops the trial",
                },
                "artifacts": {
                    "trial_json": paths["json"].relative_to(ROOT).as_posix(),
                    "eyes_npz": paths["eyes"].relative_to(ROOT).as_posix(),
                    "run_log": paths["log"].relative_to(ROOT).as_posix(),
                    "video": paths["video"].relative_to(ROOT).as_posix(),
                    "render_log": paths["render_log"].relative_to(ROOT).as_posix(),
                },
            },
            "result": {
                "outcome": outcome,
                "duration_s": float(frames[-1]["t_s"]) if frames else 0.0,
                "first_entry_s": first_entry,
                "first_entry_index": first_index,
                "first_entry_banana": None if first_index is None else first_index + 1,
                "first_entry_source_xyz_m": first_center,
                "entry_time_s": entry_times,
                "minimum_gap_m": minima,
                "entered_count": len(entered),
                "closest_banana_index": closest_index,
                "closest_banana": closest_index + 1,
                "closest_gap_m": float(min(minima)),
                "solid_crossing": solid_event,
                "expected_frames": expected_frames,
                "recorded_frames": len(frames),
                "complete": bool(status == "duration_reached" and len(frames) == expected_frames),
            },
            "scoring_trace": {
                "t_s": trace_t,
                "gap_m": trace_gaps,
                "threshold_m": THRESHOLD_M,
                "interpolation_dt_s": GAP_DT_S,
            },
            "frames": frames,
        }

    def record_initial() -> None:
        rates, raw, by_source = _odor_rates(xyz, yaw, condition)
        try:
            images = eyes.capture(fly, visible="all")
        except Exception:
            images = None
        if images is not None:
            eye_left.append(np.asarray(images[0], dtype=np.uint8))
            eye_right.append(np.asarray(images[1], dtype=np.uint8))
            eye_pose_xyz.append(xyz.copy())
            eye_pose_yaw.append(yaw)
        frames.append({
            "t_s": 0.0,
            "xyz_m": xyz.tolist(),
            "yaw_rad": yaw,
            "sensor_raw_concentration_mean_lr": raw.tolist(),
            "sensor_raw_concentration_by_source_lr": by_source.tolist(),
            "fly_qpos": np.asarray(fly.data.qpos, dtype=float).reshape(-1).tolist(),
            "odor_rates_hz_lr": rates.tolist(),
            "orn_spikes_left_per_cell": [0] * len(orn_l),
            "orn_spikes_right_per_cell": [0] * len(orn_r),
            "orn_rate_left_hz": 0.0,
            "orn_rate_right_hz": 0.0,
            "retina": None,
            "retina_record_status": "initial_pose_no_sensory_step",
            "neural_record_status": "initial_pose_no_brain_step",
            "dn_type_means": {name: [0.0, 0.0] for name in FROZEN_TYPES},
            "dn_type_scaled": {name: [0.0, 0.0] for name in FROZEN_TYPES},
            "pool_LR": [0.0, 0.0],
            "decoder_input": [0.0, 0.0],
            "cmd_yaw_rate_rad_s": 0.0,
            "surface_gap_m": list(initial_gaps),
            "minimum_gap_m": list(minima),
            "entered_2cm": [value is not None for value in entries],
            "solid_crossing": solid_event is not None,
        })

    try:
        record_initial()
        _atomic_json(paths["json"], payload("running"))
        save_log()
        for step in range(1, total_steps + 1):
            sensory_pose_xyz = xyz.copy()
            sensory_pose_yaw = yaw
            images = eyes.capture(fly, visible="all")
            left_image, right_image = (np.asarray(images[0], dtype=np.uint8), np.asarray(images[1], dtype=np.uint8))
            eye_left.append(left_image.copy())
            eye_right.append(right_image.copy())
            eye_pose_xyz.append(sensory_pose_xyz.copy())
            eye_pose_yaw.append(sensory_pose_yaw)

            rates, raw, by_source = _odor_rates(sensory_pose_xyz, sensory_pose_yaw, condition)
            retina.apply(images, dt=DT_S, mode="vision")
            before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
            brain.step(*rates, ms=10, read_orn=True)
            visual_record = retina.record()
            delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
            ol = [int(delta[index]) for index in orn_l]
            orv = [int(delta[index]) for index in orn_r]

            dn_means: dict[str, list[float]] = {}
            dn_scaled: dict[str, list[float]] = {}
            pool = [0.0, 0.0]
            for name in FROZEN_TYPES:
                means = [sum(int(delta[index]) for index in dn_indices[name][side]) / len(dn_indices[name][side])
                         for side in SIDES]
                dn_means[name] = means
                scale = float(frozen.get("scales", {}).get(name, 1.0))
                dn_scaled[name] = [means[0] / scale, means[1] / scale]
                pool[0] += dn_scaled[name][0]
                pool[1] += dn_scaled[name][1]
            command = float(decoder.step([pool[0]], [pool[1]], 1.0, DT_S))
            fly.advance(SPEED_M_S, command, DT_S)
            new_xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
            new_yaw = float(fly.yaw())

            step_solid: dict | None = None
            n_sub = int(round(DT_S / GAP_DT_S))
            for substep in range(1, n_sub + 1):
                fraction = substep / n_sub
                point = xyz + (new_xyz - xyz) * fraction
                time_s = (step - 1) * DT_S + substep * GAP_DT_S
                gaps = gaps_at(point)
                for index, gap in enumerate(gaps):
                    minima[index] = min(minima[index], gap)
                    if entries[index] is None and gap <= THRESHOLD_M:
                        entries[index] = time_s
                    if solid_event is None and step_solid is None and gap <= SOLID_M:
                        step_solid = {
                            "time_s": time_s,
                            "banana_index": index,
                            "banana": index + 1,
                            "gap_m": gap,
                            "xyz_m": point.tolist(),
                            "substep": substep,
                        }
                trace_t.append(round(float(time_s), 9))
                trace_gaps.append([round(float(gap), 9) for gap in gaps])
                if step_solid is not None:
                    solid_event = step_solid
                    break

            current_gaps = gaps_at(new_xyz)
            frames.append({
                "t_s": round(step * DT_S, 9),
                "xyz_m": new_xyz.tolist(),
                "yaw_rad": new_yaw,
                "sensor_raw_concentration_mean_lr": raw.tolist(),
                "sensor_raw_concentration_by_source_lr": by_source.tolist(),
                "fly_qpos": np.asarray(fly.data.qpos, dtype=float).reshape(-1).tolist(),
                "odor_rates_hz_lr": rates.tolist(),
                "orn_spikes_left_per_cell": ol,
                "orn_spikes_right_per_cell": orv,
                "orn_rate_left_hz": float(brain.orn_rates[0]),
                "orn_rate_right_hz": float(brain.orn_rates[1]),
                "retina": visual_record,
                "retina_record_status": "measured",
                "neural_record_status": "measured",
                "dn_type_means": dn_means,
                "dn_type_scaled": dn_scaled,
                "pool_LR": pool,
                "decoder_input": pool,
                "cmd_yaw_rate_rad_s": command,
                "surface_gap_m": current_gaps,
                "minimum_gap_m": list(minima),
                "entered_2cm": [value is not None for value in entries],
                "solid_crossing": step_solid is not None,
            })
            xyz, yaw = new_xyz, new_yaw

            if step % 50 == 0:
                _atomic_json(paths["json"], payload("running"))
                entered_count = sum(value is not None for value in entries)
                log_lines.append(
                    f"progress t={step * DT_S:.2f}s entries={entered_count}/5 "
                    f"min_gap_m={min(minima):+.6f} cmd={command:+.6f} "
                    f"xyz={_fmt(new_xyz)} yaw={new_yaw:+.6f}"
                )
                save_log()
                print(f"{stem(seed, condition)}: {step * DT_S:.1f}/{duration:.1f}s "
                      f"entries={entered_count}/5 min_gap={min(minima):+.4f} m", flush=True)
            if solid_event is not None:
                status = "solid_crossing"
                break
            if bool(getattr(fly, "ended", False)):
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

        np.savez_compressed(
            paths["eyes"],
            left=np.stack(eye_left),
            right=np.stack(eye_right),
            capture_pose_xyz_m=np.stack(eye_pose_xyz),
            capture_pose_yaw_rad=np.asarray(eye_pose_yaw, dtype=np.float64),
            t_s=np.arange(len(eye_left), dtype=np.float64) * DT_S,
        )
        document = payload(status)
        document["metadata"]["artifacts"]["eyes_npz_sha256"] = _sha_file(paths["eyes"])
        _atomic_json(paths["json"], document)
        entered_count = sum(value is not None for value in entries)
        final = (
            f"finished status={status} frames={len(frames)}/{expected_frames} "
            f"entries={entered_count}/5 first_entry_s={document['result']['first_entry_s']} "
            f"solid_crossing={document['result']['solid_crossing']}"
        )
        last = frames[-1]
        log_lines.append(
            "final_sensor_raw_mean_lr=" + json.dumps(last["sensor_raw_concentration_mean_lr"], separators=(",", ":"))
            + " rates_hz_lr=" + json.dumps(last["odor_rates_hz_lr"], separators=(",", ":"))
            + " measured_orn_hz_lr=" + json.dumps([last["orn_rate_left_hz"], last["orn_rate_right_hz"]], separators=(",", ":"))
            + " dn_type_means=" + json.dumps(last["dn_type_means"], separators=(",", ":"))
            + " per_bin_metrics=trial_json.frames"
        )
        save_log(final)
        print(f"{stem(seed, condition)}: {final}", flush=True)
        return document
    finally:
        eyes.close()
        _close_fly(fly)
        gc.collect()


def _fmt(values) -> str:
    return " ".join(f"{float(value):.9g}" for value in np.asarray(values).reshape(-1))


def cmd_trial(args) -> int:
    try:
        document = run_trial(args.seed, args.condition, Path(args.out_dir),
                             duration=args.duration, force=args.force)
    except Exception as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "trial_id": document["trial_id"],
        "status": document["status"],
        "json": str(trial_paths(Path(args.out_dir), args.seed, args.condition)["json"]),
        "result": document["result"],
    }, indent=2))
    return 0 if document["status"] in ("duration_reached", "solid_crossing") else 1
